You are writing keyword rules for a text classifier by hand. This prompt is your entire input. Do not use any tools beyond reading this prompt: no web search, no reading other files, no code execution. Answer from your own knowledge only, in a single reply.

## The task

English encyclopedia titles and short descriptions. Classify the entity described: 'company' (business organisation), 'educational_institution' (school or university), 'artist' (creator or performer), 'athlete' (sportsperson), 'office_holder' (person holding public office), 'mean_of_transportation' (vehicle or transport type), 'building' (constructed structure), 'natural_place' (geographical feature), 'village' (settlement), 'animal' (animal species or taxon), 'plant' (plant species or taxon), 'album' (recorded music release), 'film' (motion picture), 'written_work' (book, publication or other literary work).

Classes (14): `company`, `educational_institution`, `artist`, `athlete`, `office_holder`, `mean_of_transportation`, `building`, `natural_place`, `village`, `animal`, `plant`, `album`, `film`, `written_work`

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
{"keywords": {"company": ["keyword", "two words"]}, "priority": ["company", "educational_institution", "artist", "athlete", "office_holder", "mean_of_transportation", "building", "natural_place", "village", "animal", "plant", "album", "film", "written_work"], "default": "company"}
```
