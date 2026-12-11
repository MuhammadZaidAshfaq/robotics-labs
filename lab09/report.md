# Lab 09 - Abstractive text summarisation (seq2seq LSTM with attention)

**Status: partial.** Data preparation and both tokenizers are done and reproducible (`prepare_data.py`). The model was **not trained**: it needs a GPU and this run only had a single CPU core. So there is no loss curve, BLEU score, `model_weights.h5`, `generated_summaries.csv`, Exercise 2-4 results or beam-search comparison yet.

**Data:** Amazon Fine Food Reviews, first 30,000 rows of `Reviews.csv`, cleaned exactly as in the lab (lowercase, HTML removal, contraction expansion, stop words removed from the review only, kept in the summary).

## Results
| Step | Result |
|---|---|
| Rows read / after dedup and dropna | 30,000 / 28,677 |
| Reviews with <= 35 words (`max_text_len`) | 63.1% (36.9% are longer) |
| Summaries with <= 8 words (`max_summary_len`) | 94.4% |
| Pairs kept / excluded by the two limits | 17,554 / 38.8% |
| Split 80/20, `random_state=0` | 14,043 train / 3,511 test |
| Review tokenizer (fit on train only, thresh 4) | 14,935 words, 9,793 rare (65.6% of vocabulary, 5.0% of tokens), `X_voc` 5,143 |
| Summary tokenizer (fit on train only, thresh 6) | 4,984 words, 4,031 rare (80.9% of vocabulary, 9.1% of tokens), `y_voc` 954 |
| Degenerate rows (only `sostok`/`eostok`) | 615 train, 163 test, to be deleted before training |

- Exercise 1: the lab's filter excludes pairs over the limits rather than truncating them. With `max_text_len` 35 that removes 36.9% of reviews by length alone; a larger value (for example 60-80) would keep more data at a higher training cost.
- The tokenizers were reloaded and checked against a second independent run: same vocabulary, indices and counts.

## Files
`prepare_data.py`, `x_tokenizer.pkl`, `y_tokenizer.pkl`, `stats.json`, `figures/length_distribution.png`.
`Reviews.csv` is not committed (287 MB); place it in `data/` to rerun.
