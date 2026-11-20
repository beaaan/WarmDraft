You are labelling texts for a text-classification task. This prompt is your entire input. Do not use any tools beyond reading this prompt: no web search, no reading other files, no code execution. Answer from your own judgement only, in a single reply.

## The task

{description}

Classes: {class_list}

## Instructions

Give every text below exactly one class name from the list above. Reply with one JSON object and nothing else, mapping each text key to its class name, covering all {n} keys:

```json
{{"t001": "{first_class}", "t002": "{last_class}"}}
```

## Texts

{items}
