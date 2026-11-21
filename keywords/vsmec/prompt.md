You are writing keyword rules for a text classifier by hand. This prompt is your entire input. Do not use any tools beyond reading this prompt: no web search, no reading other files, no code execution. Answer from your own knowledge only, in a single reply.

## The task

Vietnamese social media comments classified by the emotion expressed. 'enjoyment' means pleasure or amusement; 'sadness', sorrow or disappointment; 'anger', irritation or rage; 'fear', anxiety or alarm; 'disgust', revulsion or strong aversion; 'surprise', astonishment at the unexpected; 'other', no identifiable emotion from these six.

Classes (7): `enjoyment`, `sadness`, `anger`, `fear`, `disgust`, `surprise`, `other`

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
{"keywords": {"enjoyment": ["keyword", "two words"]}, "priority": ["enjoyment", "sadness", "anger", "fear", "disgust", "surprise", "other"], "default": "enjoyment"}
```
