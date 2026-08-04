# DocCount Counting Protocol

The evaluator sends the original document image and the row's `prompt` field
verbatim. It does not add a system prompt, rewrite the class definition, resize
the image, or append model-specific instructions.

Every released row follows this template:

```text
Target class: {target_class}

Definition:
{class_definition}

Question:
{question}

Reason about the image carefully before answering. You should include a detailed rationale before the final answer.

The final line must contain exactly one integer in this format:
<answer>N</answer>
```

The class definition is part of the task. A model must apply its inclusion and
exclusion rules to the supplied image rather than count every visually similar
region. The primary parser accepts exactly one answer tag and requires that tag
to be the final non-whitespace content in the response.
