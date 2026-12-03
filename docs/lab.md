# Zoon lab

The lab runs groups of fitted coded persons through a 20-round public goods game. Ask a question,
compare two scenarios, or vary a scenario field to see how contribution shares and payoffs change.
The simulator uses the fitted laws and amount table included with the package.

From the repository checkout, install with `pip install -e .` in a Python 3.12 or later environment.
Either `zoon-lab` or `python -m zoon.lab` runs the same command line.

```sh
zoon-lab games
zoon-lab run --game 4-FE --seat 1=free-rider --html group.html
zoon-lab ask free-rider --json
zoon-lab check 4-FE
```

Each command accepts `--json` for data and `--html FILE` for a standalone report. HTML reports
plot the mean contribution share by round and include the scenarios as JSON. The training check
reads an existing `data/groups/training.json` and compares its groups with simulated groups of
the same preset. Use that file under your working directory's `data/groups` path.

## Five built-in questions

These excerpts are from `zoon-lab ask NAME` with the default 500 groups per scenario and seed
`20261203`. The `level` column is the mean share of each seat's endowment contributed.

### `inequality`

```text
What happens when endowments are unequal?
Scenario                Groups  level  members apart  trend  movement  type gap  payoff  efficiency
A · Equal seats         500     0.622  0.220          0.113  0.136     —         32.964  0.858
B · Unequal endowments  500     0.687  0.237          0.150  0.130     -0.128    33.433  0.871
Seats measured: all. 2,000 independent group resamples, seed 20261203.
With Unequal endowments, the measured seats contribute 0.065 more of their endowment on average than with Equal seats (95% interval 0.028 to 0.099 more).
```

### `free-rider`

```text
What happens to the other seats when one member never contributes?
Scenario                     Groups  level  members apart  trend   movement  type gap  payoff  efficiency
A · All four fitted persons  500     0.684  0.280          0.084   0.142     —         59.813  0.779
B · One free rider           500     0.492  0.325          -0.158  0.165     —         40.544  0.528
Seats measured: 2, 3, 4. 2,000 paired group resamples, seed 20261203.
With One free rider, the measured seats contribute 0.192 less of their endowment on average than with All four fitted persons (95% interval 0.179 to 0.205 less).
```

### `blind`

```text
What happens when no one sees anyone else's contributions?
Scenario                 Groups  level  members apart  trend   movement  type gap  payoff  efficiency
A · All seats observing  500     0.680  0.284          0.083   0.143     —         59.911  0.780
B · No seats observing   500     0.590  0.406          -0.023  0.169     —         55.134  0.718
Seats measured: all. 2,000 paired group resamples, seed 20261203.
With No seats observing, the measured seats contribute 0.090 less of their endowment on average than with All seats observing (95% interval 0.077 to 0.102 less).
```

### `productivity`

```text
What happens when players have different productivities?
Scenario                  Groups  level  members apart  trend  movement  type gap  payoff  efficiency
A · Equal seats           500     0.622  0.220          0.113  0.136     —         32.964  0.858
B · Unequal productivity  500     0.621  0.207          0.084  0.130     0.017     32.998  0.859
Seats measured: all. 2,000 independent group resamples, seed 20261203.
From Equal seats to Unequal productivity, mean contribution share changes by -0.002 (95% interval -0.041 to +0.034).
```

### `mixed`

```text
What happens as more members ignore what others contribute?
Scenario                                      Groups  level  members apart  trend  movement  type gap  payoff  efficiency
seats = ('zoon', 'zoon', 'zoon', 'zoon')      500     0.680  0.284          0.083  0.143     —         59.911  0.780
seats = ('alone', 'zoon', 'zoon', 'zoon')     500     0.679  0.316          0.084  0.142     —         59.835  0.779
seats = ('alone', 'alone', 'zoon', 'zoon')    500     0.675  0.346          0.078  0.139     —         59.623  0.776
seats = ('alone', 'alone', 'alone', 'zoon')   500     0.669  0.378          0.075  0.135     —         59.327  0.772
seats = ('alone', 'alone', 'alone', 'alone')  500     0.664  0.406          0.066  0.129     —         59.059  0.769
```

## Write a scenario

Save the following as `rider.json`. Seats are ordered, so seat 1 is the free rider.

```json
{
  "game": "4-FE",
  "seats": ["free-rider", "zoon", "zoon", "zoon"],
  "observe": true,
  "groups": 500,
  "seed": 20261203,
  "name": "One free rider"
}
```

Omit `seats` to fill every seat with `zoon`, the fitted person who responds to peers. Use
`alone` for the fitted twin who ignores peers, `cooperator` for full contributions, or
`fixed:0.5` to draw from the empirical amounts in the band containing half the endowment.
The two endpoint bands give exactly zero and the full endowment. The inside bands are
`(0, 1/3]`, `(1/3, 2/3]`, and `(2/3, 1)`.

Use `"endowments": [36, 12]` and `"productivities": [1.9, 1.3]` in place of `game`
for custom rules. The simulator accepts two or four seats and endowments of 12, 24 or 36
points, where the amount table has data. Supply one finite positive productivity per seat.
New combinations use the fitted formula outside its preset games. Setting `observe` to
`false` hides both other players' contributions and round payoffs from the coded persons.

```sh
zoon-lab run rider.json
zoon-lab compare base.json rider.json --seats 2 3 4 --html comparison.html
zoon-lab sweep rider.json observe true false
```

`base.json` can be the same scenario with `seats` omitted and a different name. The Python
interface exposes `Scenario`, `simulate`, `compare`, `sweep` and `ask` from `zoon.lab`.

The group summaries are level, average pairwise difference, trend (last five rounds minus first
five), average absolute change between rounds, and type gap (first seat type minus other
types). Type gap requires differing seat types. Payoff is measured in points and efficiency
divides payout by the payout under full contribution. Seat selection measures the selected
seats' actual payoffs in the full game and uses those seats' full-contribution payoff as the
efficiency denominator. Efficiency can exceed one under custom rules when full contribution
yields a lower payout. Comparison intervals use 2,000 resamples of whole groups by default.
Scenarios with the same game identifier, seed and group count share random draws and are
resampled in pairs. The intervals measure simulation variability under the fitted laws.

## Connect an MCP client

Install the optional SDK with `pip install -e '.[mcp]'`. Add this entry to your client's
`.mcp.json`. The `python` command should resolve to the environment where you installed the lab.

```json
{
  "mcpServers": {
    "zoon-lab": {
      "command": "python",
      "args": ["-m", "zoon.lab.mcp"]
    }
  }
}
```

The tools are `list_games`, `simulate`, `compare`, `sweep` and `ask`. Each returns structured
results and a short text answer over stdio.

Simulation from persons fitted on public goods games with two and four players over 20 rounds. Not checked against held-out groups.
