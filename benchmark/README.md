# ChartP-Bench

[download](https://huggingface.co/datasets/Jinsong-Li/ChartP-Bench)

Install the shared dependencies from [`../requirements.txt`](../requirements.txt) first.

`eval_api.py` expects an OpenAI-compatible vision endpoint and a local copy of the benchmark files.

Example:

```bash
OPENAI_API_KEY=... OPENAI_BASE_URL=... \
python eval_api.py \
  --input-json /path/to/chartp_annotations.json \
  --image-folder /path/to/chartp_images \
  --output-json outputs/chartp_gpt-4o.json
```
