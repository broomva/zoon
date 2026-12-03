# Audience panel

Show two or more versions of an announcement, a product or an idea to described kinds of
people, and compare how they react.

This part of the repository is separate from the coded persons of the lab. It asks a
language model to answer in each person's voice, which the rest of zoon never does. Nothing
here has been checked against real people. Read [how far to trust it](#how-far-to-trust-it)
before using a result.

## What it does

1. **Draws the people.** You describe each kind of person in a sentence and give its share
   of the audience. Each person gets an age from the range you give and an attitude to new
   things, drawn with the shares of the five adopter categories in Rogers, *Diffusion of
   Innovations*. On the `purchase` scale each person also gets one of three attitudes to
   money. The same scenario and seed always give the same people.
2. **Collects written reactions.** Every person reads every version in a separate request
   and answers the question in two or three sentences. No request sees another answer.
3. **Rates the answers.** A second set of requests reads the answers, ten at a time, mixed
   across versions and without being told which version an answer followed, and gives each
   answer a probability for every point of a five-point scale. With `--rater` a decision
   model does this step instead, one answer in each request (see
   [Rating with a decision model](#rating-with-a-decision-model)).
4. **Summarises.** For each version: the mean rating with an interval, the share of ratings
   at each point, the mean by kind of person, the difference from the first version, the
   reasons people gave, and the highest, middle and lowest answers.

## Use it

It needs the `claude` command of Claude Code, installed and signed in. Requests run with no
tools, no settings and no saved session.

```sh
uv run zoon-audience example > scenario.json   # an example to edit
uv run zoon-audience run scenario.json         # prints the result
```

The run writes three files to a directory named after the scenario file, or to `--out`:
`report.html`, `result.json` with every person, answer and rating, and `answers.jsonl`.
Running the same scenario again reads `answers.jsonl` and asks nothing twice.

Options: `--people N`, `--model NAME`, `--rater NAME`, `--workers N`, `--no-themes`, `--json`.

The local tool server of the [lab](lab.md) also offers `react` and `react_example`.

## Rating with a decision model

```sh
export GEMINI_API_KEY=...   # a key for Google's Gemini API
uv run zoon-audience run scenario.json --rater gemini-decision-1
```

Gemini Decision 1 is a model that writes no text: it reads an input and returns a
probability for each level of an ordered scale. With `--rater` it rates the answers instead
of the model that wrote them. Each request holds the question people were asked, one
answer and the five scale labels, and nothing about the version or the person. The written
reactions still come from the `claude` command, because a decision model cannot write them.

The answers and the question are sent to Google's Gemini API, which bills its use to the
key's project. The text of the versions is not sent. In `react` on the tool server, set
`rater` to `gemini-decision-1`; the server then needs the key in its environment.

On the two scenarios rated both ways so far, the two raters put the versions in the same
order and the decision model spread its ratings wider. Neither rater has been compared with
real people.

## The scenario file

```json
{
  "name": "Meeting notes, paid tier",
  "setting": "You see this announcement in the app you already use for notes.",
  "scale": "purchase",
  "question": "How likely are you to subscribe?",
  "variants": {
    "12 a month": "New: Notes Plus. ... 12 dollars a month.",
    "8 a month, paid yearly": "New: Notes Plus. ... 96 dollars a year."
  },
  "audience": [
    {"name": "Freelancers", "who": "A freelance designer who pays for their own tools",
     "share": 0.4, "ages": [22, 65]},
    {"name": "Students", "who": "A university student on the free plan",
     "share": 0.6, "ages": [18, 26]}
  ],
  "people": 40,
  "seed": 1
}
```

| Field | Meaning |
|---|---|
| `variants` | One to six versions, each a label and the text people read. The first is the one the others are compared with |
| `audience` | Kinds of people: `name`, `who` (a sentence), `share` (any positive numbers) and optional `ages` |
| `scale` | `purchase`, `try`, `support` or `share`, or a list of five labels from lowest to highest together with a `question` |
| `question` | What people are asked. Each named scale has a default |
| `setting` | Where the person meets the text, in a sentence. Optional |
| `traits` | Optional extra attributes, each a name and a list of options drawn evenly |
| `people` | Size of the panel, from 4 to 500. The default is 40 |
| `seed` | Fixes the draw of people and the order of rating |

## How far to trust it

- **It is a model's guess.** The answers are what a language model writes when asked to
  speak as a described person. They are not survey data.
- **The published evidence is narrow.** Maier and co-authors (arXiv 2510.08338) compared
  simulated and real answers on 57 surveys of purchase intent for personal care products.
  Asking a model for a number gave answers bunched in the middle of the scale; asking for
  words and rating them afterwards gave a more human spread and ranked products better.
  The paper's own limits apply here: differences by gender, region and ethnicity were not
  reproduced, simulated means spread wider than human ones, and the result measures stated
  intent, not behaviour. Announcements, ideas and other kinds of product are untested.
- **This is not that paper's method exactly.** The paper's best method rates answers by
  the similarity of text embeddings to anchor sentences. This panel uses the paper's
  second method, a model that reads the answer and rates it, changed to return a
  probability for each scale point. That change is untested against people, with either
  rater.
- **The interval is not an error bar on the truth.** It shows how much the result would
  move with a different draw of simulated people. It says nothing about how far the model
  is from real people.
- **Use it for order and reasons.** Which version does better, by roughly how much on the
  scale, and what people object to. Do not read a level as a forecast of sales, support or
  votes.
- **Model answers vary.** A run stored in `answers.jsonl` repeats exactly. A fresh run of
  the same scenario gives different words and somewhat different numbers.
