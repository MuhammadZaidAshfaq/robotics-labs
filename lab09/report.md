# Lab 09 - Abstractive text summarisation (seq2seq LSTM with attention)

**Data:** Amazon Fine Food Reviews, first 30,000 rows of `Reviews.csv`; 28,677 after removing duplicate reviews and missing values. Cleaning as in the lab: stop words removed from the review only, kept in the summary.
Pairs within `max_text_len` 35 and `max_summary_len` 8: 17,554, split 80/20 (`random_state=0`), then rows whose summary became only `sostok eostok` were deleted.

**Model:** 3 stacked LSTM encoder layers + 1 LSTM decoder with Bahdanau attention, `latent_dim` 256, `embedding_dim` 256, dropout 0.4, rmsprop, batch 64, EarlyStopping on `val_loss`. 4,281,277 parameters. Review vocabulary `X_voc` 5,128, summary vocabulary `y_voc` 957 (tokenizers fit on the training split only; rare words: 65.6% of review vocabulary covering 4.9% of tokens, 80.8% of summary vocabulary covering 9.1%).

## Training
Stopped by EarlyStopping after **17 epochs** (1,906 s on one CPU core). Best validation loss 2.030 at epoch 16; train and validation curves stay close (train loss 1.87, val 2.03 at the end), so no strong overfitting yet - the model stopped because validation loss flattened, not because it diverged. Final accuracy 64.7% train / 64.2% validation (the handout's 77.27% reference was on a GPU run; accuracy here also counts padding positions).

## BLEU (word level, corpus BLEU over 1,000 reviews each)
| | Train (1,000) | Validation (1,000) |
|---|---|---|
| Individual 1-gram | 0.129 | 0.089 |
| Individual 2-gram | 0.032 | 0.011 |
| Individual 3-gram | 0.004 | 0.001 |
| Individual 4-gram | 0.001 | 0.000 |
| Cumulative 1-gram | 0.129 | 0.089 |
| Cumulative 2-gram | 0.065 | 0.032 |
| Cumulative 3-gram | 0.026 | 0.009 |
| **Cumulative 4-gram** | **0.012** | **0.000** |

The train/validation gap (BLEU-1 0.129 vs 0.089) is a sign of some memorisation of training summaries.

The handout's reference of 0.88 is not comparable: its loop decodes 1,000 reviews but scores only the last one, as characters. Scored properly, BLEU-4 is near zero because summaries are 1-7 words and 4-word overlaps are rare; BLEU-1 is the informative figure.

## Exercises
**1 - Length limits.** Median cleaned review 27 words (75th percentile 47, 90th 75), median summary 3 words (95th percentile 9). `max_summary_len` 8 covers 94.4% of summaries; `max_text_len` 35 leaves 36.9% of reviews longer. The lab's filter drops (not truncates) pairs over either limit, so **38.8% of pairs are excluded**. About 75 words would keep most reviews at roughly twice the encoder cost.

**2 - No attention (same 17 epochs).**
| Validation | With attention | Without |
|---|---|---|
| BLEU-1 | 0.089 | 0.069 |
| BLEU-2 | 0.032 | 0.024 |
| BLEU-3 | 0.009 | 0.007 |
| BLEU-4 | 0.000 | 0.000 |
| Parameters | 4,281,277 | 3,904,957 |
| Training time | 1,906 s | 1,422 s |
| Fastest epoch | 79 s | 75 s |

Attention gives a small, consistent gain. The total-time gap is partly CPU contention during the main run; per epoch, attention costs about 5%. Both models produce mostly generic summaries ("great product"); the attention model is slightly more specific ("great popcorn" vs "great").

**3 - One encoder layer.** Parameters 4,281,277 to 3,230,653 (**-1,050,624**), training 1,906 s to 668 s (fastest epoch 79 s to 33 s), BLEU unchanged (BLEU-1 0.091 vs 0.089, BLEU-2 0.031 vs 0.032). The extra stacked layers add cost without measurable benefit at this data size.

**4 - High BLEU but factually wrong.** Review *"arrived days stale could eat bags"*, reference "stale product", prediction **"great product"**: BLEU-1 0.5 because "product" matches, but the meaning is reversed. Same for "stale popcorn" -> "great popcorn" and "not tea" -> "great tea". BLEU counts shared words, not meaning, and the one sentiment word costs no more than any other word.

## Home assignment - beam search
Same 200 validation reviews:

| | Greedy | Beam 3 | Beam 5 |
|---|---|---|---|
| BLEU-1 | 0.089 | 0.064 | 0.059 |
| BLEU-2 | 0.032 | 0.026 | 0.024 |
| BLEU-3 | 0.015 | 0.015 | 0.014 |
| BLEU-4 | 0.000 | 0.000 | 0.000 |
| Runtime per review | 33 ms | 31 ms | 29 ms |
| Summaries different from greedy | - | 107 | 128 |

Width-1 beam search reproduces greedy decoding on all 200 reviews (implementation check). Beam search lowered BLEU: ranking by total log-probability favours short outputs, so it often returns one word ("yummy", "sweet") where greedy gives "great taste", and short outputs pay BLEU's brevity penalty. It was not slower because the beams are decoded in one batched call per step and the search stops once a finished summary beats all unfinished ones; in general beam search costs about *width* times more decoder work per step.

Greedy decoding is locally optimal but can be globally poor because it commits to the most probable word at each step and never revisits it: an early word that is slightly more likely on its own ("great") can force a continuation whose whole-sentence probability is lower than a sequence that began differently. Beam search keeps several partial summaries and compares complete ones, but, as the BLEU drop shows, the most probable summary under the model is not always the best one.

## Qualitative inspection
The summaries are fluent and sometimes on target ("my dog loves these" for "the dogs love it", "great tea" for "heavenly tea"), but the model leans heavily on generic positive phrases ("great product", "great taste", "great coffee") and often misses negative sentiment: a review calling the soup "nasty, inedible, waste of money" is summarised as "great", and weak decaf coffee as "great coffee". This matches the low BLEU and the Exercise 4 cases: the model has learned the most common summary patterns of the dataset, not the specific content of each review.

## Files
`summarization.ipynb` (executed), `model_weights.h5`, `x_tokenizer.pkl`, `y_tokenizer.pkl`, `generated_summaries.csv` (1,000 validation triples), `figures/loss_curve.png`.
`Reviews.csv` is not committed (287 MB); place it in `data/` to rerun.

Changes from the handout needed to run on current TensorFlow/Keras/pandas: attention layer rewritten with `keras.ops` (same W_a, U_a, V_a maths), `acc` -> `accuracy` history keys, `%tensorflow_version 1.x` removed, the empty-summary filter fixed (`inplace=True` on a column no longer works in pandas 3), decoding batched, BLEU computed over all samples. The handout's hyper-parameter table says 300/100 but its code uses 256/256; the code values were used.
