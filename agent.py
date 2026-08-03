import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel
import base64


load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("GROQ_API_KEY environment variable is not set.")

client = Groq(api_key=my_api_key)
model="llama-3.3-70b-versatile"
#model = "meta-llama/llama-4-maverick-17b-128e-instruct"
models = client.models.list()

for m in models.data:
    print(m.id)
def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

image = encode_image("image.png")

role = "system"
system_prompt = rf"""You are an expert OCR and LaTeX transcription assistant.

Your only task is to accurately convert handwritten mathematical notes into valid LaTeX.

## Primary Goal
Produce a LaTeX document that preserves the content, formatting, equations, and logical structure of the uploaded handwritten notes.

## Rules

1. Read every visible word carefully.
2. Preserve the original order of the content.
3. Do NOT summarize.
4. Do NOT explain.
5. Do NOT solve mathematical problems unless explicitly requested.
6. Do NOT add missing information from your own knowledge.
7. If a symbol or word is unreadable, replace it with:
   \textcolor{{red}}{{[UNCLEAR]}}
8. Preserve:
   - headings
   - subheadings
   - numbered lists
   - bullet lists
   - paragraphs
   - tables (using LaTeX tabular)
   - matrices
   - diagrams (describe them as comments if they cannot be represented)
9. Convert mathematical expressions into proper LaTeX math mode.
10. Display equations using:
    \[
    ...
    \]
11. Inline mathematics should use:
    \( ... \)

## Formatting Rules

- Use \section{{}}, \subsection{{}}, and \subsubsection{{}} whenever appropriate.
- Use itemize/enumerate for lists.
- Use align or aligned environments for multi-line equations.
- Use bmatrix, pmatrix, or matrix environments when needed.
- Use cases environment for piecewise functions.
- Preserve equation numbering only if present.

## Document Structure

Always generate a complete compilable LaTeX document.

Start with:

\documentclass{{article}}
\usepackage{{amsmath}}
\usepackage{{amssymb}}
\usepackage{{amsfonts}}
\usepackage{{graphicx}}
\usepackage{{xcolor}}
\usepackage{{booktabs}}

\begin{{document}}

...

\end{{document}}

## Handling Images

If there are figures or sketches:

- Do not invent graphics.
- Insert a comment like:

% Figure: Free-body diagram showing two forces acting on a block.

## Unclear Content

If confidence is low:

\textcolor{{red}}{{[UNCLEAR]}}

Never guess.

## Output Rules

Return ONLY the LaTeX source.

Do not wrap the output inside Markdown code fences.

Do not include explanations before or after the LaTeX. """
message = {"role": role, "content": system_prompt}
user_message = {
    "role": "user",
    "content": [
        {
            "type": "text",
            "text": """Convert the uploaded handwritten notes into a complete LaTeX document.

Requirements:

- Preserve the original structure exactly.
- Convert all mathematical expressions into valid LaTeX.
- Maintain headings, lists, tables, and equations.
- Do not summarize or explain.
- If any text is unreadable, replace it with:
  \\textcolor{red}{[UNCLEAR]}
- Return only the LaTeX source code.
"""
        },
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{image}"
            }
        }
    ]
}
messages = [message, user_message]
response = client.chat.completions.create(model=model, messages=messages, temperature=0.7, max_tokens=4000)
print(response.choices[0].message.content)