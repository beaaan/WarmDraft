You are writing keyword rules for a text classifier by hand. This prompt is your entire input. Do not use any tools beyond reading this prompt: no web search, no reading other files, no code execution. Answer from your own knowledge only, in a single reply.

## The task

English news articles (title and first sentences). Classes: 'world' (international affairs, politics, conflicts), 'sports', 'business' (companies, markets, economy), 'sci_tech' (science, technology, internet, computing).

Classes (4): `world`, `sports`, `business`, `sci_tech`

## How your rules are applied

- Texts are lowercased. Links become `<url>`, phone numbers `<phone>`, email addresses `<email>`, numbers `<num>`, and masked fields `<money>`, `<name>`, `<date>`, `<time>` and similar. Punctuation is dropped.
- A keyword is 1 to 3 words. It matches a text when its words occur in the text consecutively, in that order.
- Each class scores one point per distinct keyword of that class that matches. The text gets the class with the highest score.
- Ties go to whichever tied class comes first in your `priority` list. A text that matches no keyword gets your `default` class.
- No labelled examples are used, and the rules are not trained: they are the final classifier.

## Rules

- `keywords`: one entry per class, using exactly the class names above, each a list of 1 to 40 keywords.
- `priority`: every class exactly once.
- `default`: one class name.
- Reply with one JSON object and nothing else, in this shape:

```json
{"keywords": {"world": ["keyword", "two words"]}, "priority": ["world", "sports", "business", "sci_tech"], "default": "world"}
```
