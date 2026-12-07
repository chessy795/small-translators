# Can a home computer translate as well as the cloud? Small open translation models against frontier models on quality, regional variety and speed

Peter Pang · Independent Researcher, Hong Kong · ORCID [0009-0006-5503-0604](https://orcid.org/0009-0006-5503-0604)

Correspondence: via the ORCID profile above · Preprint v1.1, December 2026 · not peer reviewed

Code and data are at https://github.com/chessy795/small-translators, archived at https://doi.org/10.5281/zenodo.24925484.


## Abstract

Tools that translate subtitles and web pages for language learners usually send every sentence to a cloud service, although open translation models now run on a home computer, keep the text private and cost nothing per sentence. Whether a tool can rely on them depends on how much quality they give up, whether they write the variety of the language the user asked for, and how fast they run. We translated the same 1,000 segments with 23 systems. The test set held 200 English segments of news, social media, YouTube speech and fiction (WMT24++) translated into Taiwan Mandarin, Japanese, Korean and Mexican Spanish, and 200 Taiwan Mandarin news segments (NTREX-128) translated into English. The systems were 13 open translation models of 0.8 to 12 billion parameters on one consumer GPU, four cloud language models (GPT-6.1 Terra, GPT-6 Luna, Claude Opus 5.5, Claude Haiku 5.5), Google's cloud translation service, a 35B general model and four older or general small models. Under COMET-22 Google Translate (0.875) and GPT-6.1 Terra (0.874) led by 0.002 to 0.003, and two open models of 7 to 9 billion parameters (Index-Translate 9B and Hy-MT2 7B, both 0.872) could not be separated from Claude Opus 5.5 and GPT-6 Luna. PLaMo 3 Translate 2B (0.864) was about 0.010 behind the leaders and level with TranslateGemma 12B, and Claude Haiku 5.5 (0.854) had a lower mean than six open models of 2B or less. The systems differed far more in variety fidelity than in average quality. Asked for Traditional Chinese, Index-Translate 2B wrote Simplified characters in 64 of 200 outputs and Cantonese wording in 26, and its 9B sibling wrote Simplified characters in 22 while ranking among the top five by COMET. On the consumer GPU the 2B-class models translated a segment in 0.2 to 0.8 seconds and the 7B to 9B models in 0.5 to 2.6 seconds. A tool that serves speakers of a specific variety should check script and variety directly when it chooses a model, because average quality scores do not reveal these errors.

**Keywords:** machine translation; small language models; on-device translation; language variety; Traditional Chinese; computer-assisted language learning

## 1. Introduction

Machine translation has become part of how people learn languages from authentic material. A learner watching a Taiwanese YouTube channel reads translated subtitles, and a learner in Taipei reading an English page asks for Traditional Chinese. Most browser tools that offer this call a cloud service for every sentence. The service is fast and accurate, but it sends what the learner watches and reads to a third party, it can cost money per character, and it fails offline.

Open translation models small enough for a home computer remove those costs, and the last two years have produced several families of them. Their developers report strong scores on public test sets (Li et al., 2026; Zheng et al., 2026a, 2026b), but each report uses its own hardware, prompts and comparison systems, so the numbers cannot be set side by side, and a tool builder cannot tell from them how far a 2B model on a gaming PC stands from the best cloud model. Independent work has been narrower. Wong and Weng (2026) measured CPU latency and quality for subtitle models in one direction, English to Taiwan Mandarin, and the WMT 2026 compression task examined how far large translators can be shrunk on server hardware (Gowda et al., 2026). The longer line of efficient translators, from Marian (Junczys-Dowmunt et al., 2018) to the distilled NLLB models (NLLB Team, 2024), predates the current LLM-based specialists.

Average quality is also only part of what a user sees. Chinese, Spanish and Portuguese each have more than one written standard, and a model that writes Simplified characters for a reader in Taiwan produces text that reader may reject even when the meaning is right. FRMT (Riley et al., 2023) showed that region-aware references can separate Taiwan from Mainland Mandarin, yet the vendor reports above give no count of script or variety errors, and it remains untested whether the quality metrics they rely on would register such errors at all.

What is missing, then, is a single comparison on one consumer machine and one prompt path that reports quality, variety errors and speed together, with frontier cloud models translating the same segments as a ceiling. This paper provides one for five language directions. It asks whether a learner's tool can rely on a translator that runs at home, and it answers in three parts.

- How close do open translation models of 0.8 to 12 billion parameters come to frontier cloud models, per language direction?
- How often do they write the wrong script or variety, and do average quality metrics notice?
- How fast are the small models on one consumer GPU?

## 2. Method

### 2.1 Systems

Table 1 lists the 23 systems with complete outputs for all 1,000 segments.

**Table 1.** Systems compared. Quantisation refers to llama.cpp GGUF formats, and CT2 is CTranslate2.

| Group | System | Parameters | Weights and engine |
|---|---|---|---|
| Open translators | PLaMo 3 Translate 0.8B, 2B, 8B | 0.8B, 2B, 8B | Q4_K_M, llama.cpp |
| | Hy-MT2 1.8B | 1.8B | Q8_0 and Q4_K_M, llama.cpp |
| | Hy-MT2 7B | 7B | Q4_K_M, llama.cpp |
| | Hy-MT3 1.8B, 7B | 1.8B, 7B | Q4_K_M, llama.cpp |
| | Index-Translate 2B, 9B | 2B, 9B | Q4_K_M, llama.cpp |
| | TranslateGemma 4B, 12B | 4B, 12B | Q4_K_M, llama.cpp |
| | LMT-60 0.6B | 0.6B | Q4_K_M, llama.cpp |
| General local models | Qwen3.5 0.8B | 0.8B | Q4_K_M, llama.cpp |
| | Qwen4 35B-A3B | 35B (3B active) | IQ3_S, Strata engine, 4K context |
| Older encoder-decoders | NLLB-200 distilled 600M, mBART-50, M2M-100 418M | 0.4–0.6B | int8, CT2 on CPU |
| Cloud | GPT-6.1 Terra (medium reasoning effort), GPT-6 Luna (max effort) | not disclosed | Codex CLI |
| | Claude Opus 5.5 (medium effort), Claude Haiku 5.5 (extra-high effort) | not disclosed | Claude Code CLI |
| | Google Cloud Translation (NMT) | not disclosed | Basic (v2) API |

All local GPU models ran on one AMD Radeon RX 6800 XT (16 GiB; Vulkan backend for llama.cpp, HIP for Strata) with an Intel Core i7-13700K and 96 GB of RAM. The open translators ran through the translation endpoint of the local companion service of a browser extension for learning from YouTube, so that prompts matched what users receive, and each translator used the prompt template its developers recommend. The service requested Chinese output with the code zh-Hant and Spanish with es. It did not name Taiwan or Mexico, although the references are Taiwan Mandarin and Mexican Spanish. The general models received the companion's plain instruction ("Translate the following English text into Traditional Chinese…"), and the cloud models received the same wording.

The cloud models were called through their providers' command-line agents with tools disabled. The two Claude models received one segment per call. The two GPT models received 20 segments of the same direction per call as a numbered list, because the Codex agent adds a large fixed prompt to every call. Neighbouring segments in a batch could act as context, so the two cloud families were not tested under identical conditions. Google Cloud Translation was called through its Basic (v2) API with the standard neural model, one segment per request. Its target code for Chinese was zh-TW, which names Taiwan, while the other systems were asked for Traditional Chinese without a region.

**Malformed cloud replies.** The Claude command-line agent occasionally returned something other than a translation, such as its own internal control tags, short scratch notes ("案: Flake = Jeff Flake."), an echo of our request wrapper, a remark about its system prompt, or text decoded with the wrong character set. We found these after a first scoring and then retried each such call, which affected 12 of 1,000 Opus replies (10 of them from Taiwan Mandarin to English) and 6 of 1,000 Haiku replies. Tags and wrong decoding are unambiguous, while the scratch-note rule (an English output that contains Chinese and is under 40% of the reference length) and the system-prompt rule are judgements about content, so we report both scores. Opus scored 0.868 and Haiku 0.852 COMET before the retries, and 0.872 and 0.854 after them. The same rules flagged 3 of the 19,000 local outputs, all genuine mixed-language translations, which were kept. Ordinary errors by the cloud models, such as copying the English source or writing Simplified characters, were not retried and count against them.

### 2.2 Test data

**English source.** From WMT24++ (Deutsch et al., 2025) we drew 200 English segments with human post-edited references in Taiwan Mandarin (zh_TW), Japanese, Korean and Mexican Spanish, made up of 60 news, 60 social media, 60 YouTube speech and 20 literary segments from 110 documents. The same English segments were used for all four targets.

**Reverse direction.** From NTREX-128 (Federmann et al., 2022) we drew 200 news segments from 96 articles, with the human Taiwan Mandarin translation as input and the English original as the reference.

### 2.3 Measures

- **Quality.** Reference-based COMET (wmt22-comet-da; Rei et al., 2022), averaged over segments and scored on CPU in 32-bit precision. Repeated forward passes matched the stored scores to within 0.0001.
- **Uncertainty.** Paired bootstrap with 2,000 resamples. Each resample draws whole source documents (articles, threads, videos, works) within each text type, a drawn English document brings its segments in all four target directions, and every system uses the same draws. Each system is compared with PLaMo 3 Translate 2B, the small model a tool would most plausibly ship, and with the top system. The comparisons are exploratory and not adjusted for multiple testing.
- **Variety and script flags.** For the Taiwan Mandarin target, an output was flagged if it contained a character that OpenCC and Windows both convert from Simplified to Traditional (excluding forms shared or accepted in Taiwan), or Cantonese grammatical markers. The same checks flagged none of the 200 human references. For the five systems of our earlier version, ambiguous hits (names, quotations, short phrases) were reviewed by hand, giving 24 overrides, and flags for the other 17 systems are automatic. Only the script and Cantonese counts are reported, because they are deterministic, while language-identification flags misfire on short and mixed-language segments.
- **Speed and memory.** Seconds per segment for one complete request at a time after an untimed warm-up, and dedicated GPU memory of the serving process. The five systems of our earlier version were timed on all 200 segments per direction. Seven further open translators were timed in a second pass on 20 segments per direction with a newer llama.cpp build, with PLaMo 3 Translate 2B repeated as an anchor (Section 3.4).

## 3. Results

### 3.1 Quality

The leading open models reached the cloud systems' range (Table 2, Figure 1). Google Translate (0.875) and GPT-6.1 Terra (0.874) had the highest means and could not be separated from each other (difference 0.0005 [−0.0020, +0.0029]). The next four systems, two open and two cloud, lay within 0.0003 of one another. They were Index-Translate 9B, Hy-MT2 7B, Claude Opus 5.5 and GPT-6 Luna, all between 0.871 and 0.872. The leaders' margin over each of them was 0.002 to 0.003 COMET with intervals that only just excluded zero (Google Translate over Index-Translate 9B, 0.0028 [0.0006, 0.0048]), a difference that is likely below what human raters would notice (Kocmi et al., 2024). Within single directions no system stood clear except once. Google Translate had the highest score for Japanese, Korean and Spanish and Hy-MT2 7B for Taiwan Mandarin, yet each of these margins over the runner-up included zero, and only for Taiwan Mandarin to English did the leader, Terra, separate from the next system (Luna, 0.005 [0.002, 0.009]).

![Figure 1](figs/fig1_comet_vs_plamo2b.png)

**Figure 1.** Difference in mean COMET from PLaMo 3 Translate 2B over all 1,000 segments, with 95% document bootstrap intervals, for the 18 leading systems. The five weakest systems (Table 2) lie 0.07 to 0.12 below the reference and are omitted.

**Table 2.** Mean COMET by direction (200 segments each) and overall (1,000), with the overall difference from PLaMo 3 Translate 2B (95% document bootstrap interval). Systems are ordered by overall COMET, and bold marks the highest score in each column.

| System | en→zh_TW | en→ja | en→ko | en→es | zh_TW→en | Overall | vs PLaMo 2B |
|---|---|---|---|---|---|---|---|
| Google Translate (cloud) | 0.867 | **0.894** | **0.892** | **0.855** | 0.865 | **0.875** | +0.011 [+0.008, +0.013] |
| GPT-6.1 Terra (cloud) | 0.865 | 0.892 | 0.888 | 0.851 | **0.875** | 0.874 | +0.010 [+0.007, +0.013] |
| Index-Translate 9B | 0.864 | 0.891 | 0.892 | 0.850 | 0.862 | 0.872 | +0.008 [+0.006, +0.010] |
| Hy-MT2 7B | **0.868** | 0.889 | 0.889 | 0.850 | 0.862 | 0.872 | +0.008 [+0.005, +0.010] |
| Claude Opus 5.5 (cloud) | 0.864 | 0.893 | 0.883 | 0.851 | 0.867 | 0.872 | +0.008 [+0.005, +0.011] |
| GPT-6 Luna (cloud) | 0.865 | 0.889 | 0.884 | 0.850 | 0.870 | 0.871 | +0.008 [+0.005, +0.010] |
| PLaMo 3 Translate 8B | 0.864 | 0.890 | 0.885 | 0.841 | 0.857 | 0.867 | +0.003 [+0.002, +0.005] |
| Hy-MT3 7B | 0.862 | 0.887 | 0.881 | 0.847 | 0.857 | 0.867 | +0.003 [+0.000, +0.005] |
| TranslateGemma 12B | 0.860 | 0.884 | 0.885 | 0.840 | 0.854 | 0.865 | +0.001 [−0.003, +0.004] |
| PLaMo 3 Translate 2B | 0.862 | 0.887 | 0.881 | 0.833 | 0.857 | 0.864 | (reference) |
| Hy-MT2 1.8B (Q8_0) | 0.861 | 0.875 | 0.883 | 0.848 | 0.852 | 0.864 | −0.000 [−0.003, +0.002] |
| Hy-MT3 1.8B | 0.858 | 0.879 | 0.874 | 0.837 | 0.848 | 0.859 | −0.005 [−0.008, −0.002] |
| Hy-MT2 1.8B (Q4_K_M) | 0.860 | 0.867 | 0.877 | 0.838 | 0.847 | 0.858 | −0.006 [−0.009, −0.004] |
| Index-Translate 2B | 0.840 | 0.878 | 0.876 | 0.836 | 0.856 | 0.857 | −0.007 [−0.010, −0.004] |
| PLaMo 3 Translate 0.8B | 0.857 | 0.882 | 0.874 | 0.817 | 0.850 | 0.856 | −0.008 [−0.011, −0.005] |
| Claude Haiku 5.5 (cloud) | 0.843 | 0.870 | 0.862 | 0.839 | 0.858 | 0.854 | −0.010 [−0.014, −0.005] |
| TranslateGemma 4B | 0.853 | 0.874 | 0.869 | 0.828 | 0.847 | 0.854 | −0.010 [−0.013, −0.007] |
| Qwen4 35B-A3B | 0.848 | 0.850 | 0.857 | 0.833 | 0.857 | 0.849 | −0.015 [−0.019, −0.012] |
| LMT-60 0.6B | 0.787 | 0.803 | 0.783 | 0.745 | 0.845 | 0.793 | −0.071 [−0.079, −0.065] |
| mBART-50 | 0.767 | 0.782 | 0.807 | 0.729 | 0.826 | 0.782 | −0.082 [−0.088, −0.076] |
| NLLB-200 600M | 0.681 | 0.763 | 0.795 | 0.800 | 0.823 | 0.772 | −0.092 [−0.098, −0.086] |
| Qwen3.5 0.8B | 0.800 | 0.716 | 0.705 | 0.738 | 0.820 | 0.756 | −0.108 [−0.117, −0.099] |
| M2M-100 418M | 0.701 | 0.750 | 0.738 | 0.726 | 0.790 | 0.741 | −0.123 [−0.134, −0.113] |

One step below, the 2B class gave up about 0.01. PLaMo 3 Translate 2B and Hy-MT2 1.8B (Q8_0) were level at 0.864, 0.010 behind Terra [−0.013, −0.007], and neither could be separated from TranslateGemma 12B, a model six times their size. Two choices inside this class cost measurable quality. Hy-MT3 1.8B, the newer generation of Hy-MT2 1.8B, scored 0.005 lower than its predecessor, and lowering Hy-MT2 1.8B from 8-bit to 4-bit weights cost 0.006, mostly in Japanese (0.875 to 0.867) and in the reverse direction (0.852 to 0.847).

Size helped within every family but explained little across families (Figure 2). The larger sibling was reliably better in all five families (PLaMo 3 Translate, Hy-MT2, Hy-MT3, Index-Translate and TranslateGemma), with gaps of 0.003 to 0.015 and intervals excluding zero. Across families the order followed translation training more than parameter count, since the general Qwen4 35B-A3B model scored below every dedicated open translator of 1.8B or more, and its Japanese score (0.850) was the lowest among the 18 leading systems.

![Figure 2](figs/fig3_size_vs_quality.png)

**Figure 2.** Model size against mean COMET. Lines join members of one open translator family, and dashed lines mark the cloud models, whose sizes are not disclosed.

A smaller cloud model was not a safe substitute for a local one. Claude Haiku 5.5 scored 0.010 below PLaMo 3 Translate 2B [−0.014, −0.005] and could not be separated from PLaMo 3 Translate 0.8B (0.002 [−0.003, +0.006]), a model small enough for a phone. Its losses were largest in the three Asian targets, where it sometimes copied the English source or added commentary to the translation.

The older encoder-decoder models and the general Qwen3.5 0.8B lay 0.07 to 0.12 COMET below PLaMo 2B and serve as a floor. Two further systems were tested on part of the data (Table 3). Sotto, a pair of models fine-tuned from LMT-60 (Luo et al., 2025) for English-to-Taiwan subtitles (Wong & Weng, 2026), scored 0.790 (0.6B) and 0.803 (1.7B) on the 200 Taiwan Mandarin segments against 0.862 for PLaMo 2B. Its training data are unpunctuated subtitles, a style that COMET may penalise on news and fiction, so the comparison probably understates it on its intended task. OPUS-MT scored 0.694 to 0.804 in the three directions it covers.

**Table 3.** Systems with partial coverage (mean COMET over the segments shown).

| System | Directions | Segments | COMET | PLaMo 2B on the same segments |
|---|---|---|---|---|
| Sotto 0.6B | en→zh_TW | 200 | 0.790 | 0.862 |
| Sotto 1.7B | en→zh_TW | 200 | 0.803 | 0.862 |
| OPUS-MT | en→zh_TW / en→es / zh_TW→en | 200 each | 0.694 / 0.794 / 0.804 | 0.862 / 0.833 / 0.857 |

### 3.2 Variety fidelity

The systems differed much more in whether they wrote the requested variety than in average quality (Table 4, Figure 3). Asked for Traditional Chinese, Index-Translate 2B wrote Simplified characters in 64 of 200 outputs and Cantonese wording in 26. The open translators of 7B and above were mostly clean, with the one exception of Index-Translate 9B, which wrote Simplified characters in 22 outputs (11%) while ranking among the top five systems by COMET. The general models leaked as well, Qwen4 35B-A3B in 28 outputs (14%) and Qwen3.5 0.8B in 37. Among the cloud systems Google Translate and the two GPT models had no flagged output, Opus had 2 and Haiku 6. Five open translators (PLaMo 3 Translate 0.8B, 2B and 8B, Hy-MT3 7B and TranslateGemma 4B) had at most one.

![Figure 3](figs/fig2_quality_vs_variety.png)

**Figure 3.** Mean COMET against the number of Taiwan Mandarin outputs containing Simplified characters, for the 18 leading systems. High average quality and frequent script errors occur together (Index-Translate 9B).

**Table 4.** Taiwan Mandarin outputs (of 200) containing Simplified characters or Cantonese wording.

| System | Simplified | Cantonese wording |
|---|---|---|
| Google Translate | 0 | 0 |
| GPT-6.1 Terra, GPT-6 Luna | 0, 0 | 0, 0 |
| Claude Opus 5.5 / Haiku 5.5 | 2 / 6 | 0 / 0 |
| PLaMo 3 Translate 0.8B / 2B / 8B | 1 / 0 / 0 | 0 / 0 / 0 |
| Hy-MT2 1.8B Q8_0 / Q4_K_M / 7B | 6 / 5 / 2 | 0 / 0 / 0 |
| Hy-MT3 1.8B / 7B | 1 / 0 | 1 / 0 |
| TranslateGemma 4B / 12B | 0 / 5 | 0 / 0 |
| Index-Translate 2B / 9B | 64 / 22 | 26 / 0 |
| Qwen3.5 0.8B / Qwen4 35B-A3B | 37 / 28 | 0 / 0 |
| NLLB-200 600M | 20 | 0 |
| LMT-60 0.6B / mBART-50 / M2M-100 | 194 / 195 / 192 | 0 / 0 / 0 |

*Note.* LMT-60, mBART-50 and M2M-100 offer no separate Traditional Chinese target as they were called, so their Simplified output reflects the interface and not a failure to follow the request. Counts for the five systems of our earlier version include 24 hand-reviewed overrides, and the others are automatic.

COMET registered these errors only weakly. Index-Translate 2B's Taiwan Mandarin score (0.840) was 0.022 below PLaMo 2B's, but the 9B model, with 22 flagged outputs, scored 0.864 and was level with PLaMo 2B, which had none. System averages cannot isolate what a script error costs in the metric, but they do show that a high average can coexist with many flagged outputs. A reader in Taiwan would notice Simplified characters in one output in nine at once, and nothing in the average score would warn the tool builder.

### 3.3 Game dialogue against official translations

To see how the numbers carry over to a harder localisation task, we scored 512 Chinese-to-Spanish game dialogue lines translated by PLaMo 3 Translate 0.8B against the game's official Spanish release, of which 356 could be matched to an official line by book, chapter and line number. The model reached a mean COMET of 0.777 and a corpus chrF (Popović, 2015) of 40.4, with COMET of 0.782 on the main story (136 lines), 0.788 on character files (129), 0.761 on events (79) and 0.724 on other lines (12). These scores are below the 0.817 the same model reached on English-to-Spanish WMT24++ text, but source language, domain and reference type all differ between the two tests, so the gap cannot be attributed to any one of them, and official localisers rewrite jokes and names freely, which a reference-based metric counts as error. Game text is not redistributed, and the repository holds only line identifiers and scores.

### 3.4 Speed, memory and cost

The small models answered in well under a second (Table 5). With one request at a time, the 2B-class models took 0.20 to 0.80 seconds per segment and the 0.8B model 0.12 to 0.36 seconds, against 0.54 to 1.25 seconds for Index-Translate 9B. The 9B model needed 5.3 GiB of GPU memory, the 2B-class models 1.5 to 2.4 GiB and the 0.8B model 0.6 GiB.

**Table 5.** Mean seconds per segment (warm, one request at a time) and dedicated GPU memory in GiB as reported by Windows for the serving process.

| Model | en→zh_TW | en→ja | en→ko | en→es | zh_TW→en | GPU memory (GiB) |
|---|---|---|---|---|---|---|
| PLaMo 3 Translate 2B | 0.55 | 0.34 | 0.80 | 0.59 | 0.20 | 2.05 |
| Hy-MT2 1.8B (Q8_0) | 0.67 | 0.69 | 0.75 | 0.79 | 0.25 | 2.38 |
| PLaMo 3 Translate 0.8B | 0.24 | 0.17 | 0.36 | 0.30 | 0.12 | 0.60 |
| Index-Translate 2B | 0.40 | 0.44 | 0.63 | 0.66 | 0.29 | 1.46 |
| Index-Translate 9B | 1.11 | 1.22 | 1.25 | 1.24 | 0.54 | 5.33 |

A second pass under the same single-request conditions timed seven further open translators on 20 segments per direction (Table 6). PLaMo 3 Translate 2B, repeated as an anchor, averaged 0.50 seconds per segment in both passes, so the two passes are comparable for that model. The remaining 1.8B models stayed under 0.75 seconds per segment and TranslateGemma 4B at or under 1.0, while the 7B and 8B models took 0.5 to 2.6 seconds and TranslateGemma 12B 1.0 to 2.5. Quality at the top of the open range costs about three times the latency of the 2B class, since Hy-MT2 7B averaged 1.43 seconds per segment against 0.50 for PLaMo 3 Translate 2B, for a gain of 0.008 COMET. The weight files of the 7B and 8B models are 4.3 to 4.9 GiB and that of TranslateGemma 12B is 6.8 GiB, which fits mid-range consumer GPUs. The general models, the encoder-decoders (which ran on the CPU) and the cloud systems were not timed under these conditions, and their logged times are in the repository without being reported here.

**Table 6.** Second timing pass, with mean seconds per segment (warm, one request at a time, 20 segments per direction) and decoding speed in tokens per second.

| Model | en→zh_TW | en→ja | en→ko | en→es | zh_TW→en | Mean | Tokens/s |
|---|---|---|---|---|---|---|---|
| PLaMo 3 Translate 2B (anchor) | 0.56 | 0.35 | 0.81 | 0.58 | 0.23 | 0.50 | 193 |
| Hy-MT2 1.8B (Q4_K_M) | 0.48 | 0.57 | 0.58 | 0.55 | 0.22 | 0.48 | 217 |
| Hy-MT3 1.8B | 0.59 | 0.73 | 0.71 | 0.63 | 0.24 | 0.58 | 179 |
| TranslateGemma 4B | 0.81 | 0.93 | 1.00 | 0.97 | 0.43 | 0.83 | 108 |
| PLaMo 3 Translate 8B | 1.37 | 0.91 | 2.15 | 1.45 | 0.50 | 1.28 | 73 |
| Hy-MT2 7B | 1.28 | 1.79 | 2.17 | 1.35 | 0.53 | 1.43 | 78 |
| Hy-MT3 7B | 1.40 | 2.14 | 2.56 | 1.57 | 0.60 | 1.66 | 67 |
| TranslateGemma 12B | 2.18 | 2.35 | 2.52 | 2.14 | 1.01 | 2.04 | 46 |

*Note.* The second pass used a newer llama.cpp build than the first, so Table 5 and Table 6 should be compared through the anchor model only.

Batch work on the same hardware is much faster than single requests suggest. In a separate test on Chinese game dialogue translated into Spanish, PLaMo 3 Translate 0.8B served by four processes with eight parallel slots each translated 512 lines in 19 to 20 seconds, about 1,540 to 1,630 lines per minute, at a mean of 1.20 seconds per request under that load.

Cloud calls carry a direct price that local models do not. Through the provider's command-line agent the 1,000 Opus 5.5 translations cost US$8.21 and the Haiku 5.5 translations US$0.34, while the GPT models ran under a subscription with no per-call price. The 225,476 input characters sent to Google Translate fell within the service's free monthly allowance of 500,000 characters and would cost about US$4.51 at its list price of US$20 per million. Local models cost nothing per segment once the hardware is owned.

## 4. Discussion

On four language pairs and one consumer machine, open translation models of 7 to 9 billion parameters came within 0.003 COMET of the best cloud systems, and 2B models within about 0.010. Index-Translate 9B and Hy-MT2 7B could not be told apart from Claude Opus 5.5 and GPT-6 Luna, and only Google Translate and GPT-6.1 Terra were ahead, by a margin too small to matter to most readers. This agrees in direction with the developers' own reports for these families (Li et al., 2026; Zheng et al., 2026a), and adds what those reports lack, which is the same segments, prompts and hardware for every open model, intervals on every difference, and cloud models as a ceiling. We describe the leading systems as not separable by COMET-22 under our protocols and make no claim about their order, because the cloud models received different prompts, batch sizes and reasoning effort.

A reference-based metric may also understate the strongest systems, which would explain why the cloud language models did not pull further ahead, although we tested neither of the two mechanisms we can name. The WMT24++ references are post-edited machine translations and may favour literal output, and a single reference cannot reward a freer rendering that a human would accept. That a conventional translation service scored level with the strongest language model is consistent with this reading, since COMET-22 was trained on human judgements of output from systems of that kind, but it does not establish it. Human judgement on a sample would be needed to tell how much quality COMET misses at the top of the table.

The more consequential difference between systems was variety fidelity, which the quality metric did not capture. Index-Translate 9B was among the top five by COMET while writing Simplified characters in 11% of its Taiwan Mandarin outputs, and the general Qwen4 model did so in 14%. FRMT (Riley et al., 2023) established that regional varieties can be evaluated separately, and our counts show that for current open translators the need is practical, since two models that an average score would recommend fail the reader in Taiwan about once in every seven to nine outputs. The check that exposes this is cheap, a character conversion table and a list of Cantonese markers, and a tool should run it for every target it supports before it chooses a model.

For a tool builder the results suggest an order of decisions. Translation training mattered more than size across families, since PLaMo 2B and Hy-MT2 1.8B matched TranslateGemma 12B and every dedicated translator of 1.8B or more beat the 35B general model. Within a family the larger sibling was always better, so a user with more GPU memory gains from it at roughly three times the latency, and within a model the 8-bit weights were worth their extra memory for Hy-MT2 1.8B. A smaller cloud model was not a safe default either, since Claude Haiku 5.5 fell 0.010 below PLaMo 2B. No model was best in every direction, so a tool that can load more than one could choose by target language.

### 4.1 Limitations

Three limits bear directly on the claims. The first concerns the metric. COMET is reference-based and no human evaluation was done, so the equivalence of open and cloud models holds for COMET-22 on post-edited references and may not hold for human preference. The second concerns the cloud comparison. The cloud models were called through command-line agents and not their direct APIs, the GPT models saw 20 segments per call and the Claude models one, Google Translate was asked for zh-TW while the other systems were asked for Traditional Chinese without a region, a retry rule for malformed agent replies was introduced after a first scoring (Section 2.1), and cloud model versions change without notice, so their scores describe December 2026. The third concerns the variety counts. The flags detect Simplified characters and a list of Cantonese markers and can miss subtler regional usage, they were not audited by a native reader from Taiwan, and for 17 systems they were not reviewed by hand.

The scope is also narrow. The comparison covers five directions with 200 segments each on one hardware setup, timings cover the open translators only, the second timing pass used 20 segments per direction, and timings on other GPUs, CPUs or phones will differ. All open models ran with the prompts of one tool and with quantised weights, the service requested zh-Hant and es without naming a region, and overlap between the test sets and model training data cannot be ruled out. The game-dialogue check uses one model, one target language and a separate parallel setup, covers 356 of 512 lines, and its references are free localisations.

## 5. Conclusion

On one consumer GPU, open translation models of 7 to 9 billion parameters came within 0.003 COMET of the best cloud systems on four language pairs, and 2B models within 0.01 while translating a segment in well under a second. The differences that a user would notice lay in whether a model wrote the variety that was asked for, which average quality metrics barely detect. A learner's tool can rely on a translator that runs at home for average quality and speed, provided its builder checks script and variety directly for each target language.

## Declarations

**Funding.** None. **Competing interests.** None. **Data availability.** Model outputs, segment scores, flags, analysis and figure code, the retried cloud replies and the exact WMT24++ and NTREX-128 sample manifests are at the repository above. WMT24++ is released under Apache 2.0 and NTREX-128 under CC BY-SA 4.0. Game dialogue text is not redistributed. **Use of language models.** Claude (Anthropic) and Codex (OpenAI) assisted with coding, running the benchmark and writing; the author checked all results and is responsible for the content. Two of the evaluated systems are Anthropic models and two are OpenAI models.

## Open practices statement

All outputs, scores and code are openly available at the repository above. The study was not preregistered.

## References

Deutsch, D., Briakou, E., Caswell, I., Finkelstein, M., Galor, R., Juraska, J., Kovacs, G., Lui, A., Rei, R., Riesa, J., Rijhwani, S., Riley, P., Salesky, E., Trabelsi, F., Winkler, S., Zhang, B., & Freitag, M. (2025). WMT24++: Expanding the language coverage of WMT24 to 55 languages & dialects. arXiv. https://arxiv.org/abs/2502.12404

Federmann, C., Kocmi, T., & Xin, Y. (2022). NTREX-128 – News test references for MT evaluation of 128 languages. In *Proceedings of the First Workshop on Scaling Up Multilingual Evaluation* (pp. 21–24). https://aclanthology.org/2022.sumeval-1.4/

Gowda, T., Gaido, M., Grundkiewicz, R., & Negri, M. (2026). Findings of the WMT 2026 shared task on model compression: No free lunch at extreme compression. In *Proceedings of the Eleventh Conference on Machine Translation* (pp. 1080–1090). https://aclanthology.org/2026.wmt-main.52/

Junczys-Dowmunt, M., Heafield, K., Hoang, H., Grundkiewicz, R., & Aue, A. (2018). Marian: Cost-effective high-quality neural machine translation in C++. In *Proceedings of the 2nd Workshop on Neural Machine Translation and Generation* (pp. 129–135). https://aclanthology.org/W18-2716/

Kocmi, T., Zouhar, V., Federmann, C., & Post, M. (2024). Navigating the metrics maze: Reconciling score magnitudes and accuracies. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics* (pp. 1999–2014). https://doi.org/10.18653/v1/2024.acl-long.110

Li, T., Yu, M., Shi, C., Zhang, L., Chen, Q., Zhou, Y., Qi, J., Liu, J., Feng, Y., Cui, Z., Yan, T., & Index LLM Team. (2026). Index-Translate: A multilingual translation model family – text, speech, controlled dubbing, and long-document translation. arXiv. https://arxiv.org/abs/2609.40181

Luo, Y., Xu, Z., Ouyang, Y., Yang, M., Lin, D., Chang, K., Zheng, T., Li, B., Feng, P., Du, Q., Xiao, T., & Zhu, J. (2025). NiuTrans.LMT: Toward inclusive and scalable multilingual machine translation with LLMs. arXiv. https://arxiv.org/abs/2511.07003

NLLB Team. (2024). Scaling neural machine translation to 200 languages. *Nature, 630*, 841–846. https://doi.org/10.1038/s41586-024-07335-x

Popović, M. (2015). chrF: Character n-gram F-score for automatic MT evaluation. In *Proceedings of the Tenth Workshop on Statistical Machine Translation* (pp. 392–395). https://aclanthology.org/W15-3049/

Rei, R., de Souza, J. G. C., Alves, D., Zerva, C., Farinha, A. C., Glushkova, T., Lavie, A., Coheur, L., & Martins, A. F. T. (2022). COMET-22: Unbabel-IST 2022 submission for the metrics shared task. In *Proceedings of the Seventh Conference on Machine Translation* (pp. 578–585). https://aclanthology.org/2022.wmt-1.52/

Riley, P., Dozat, T., Botha, J. A., Garcia, X., Garrette, D., Riesa, J., Firat, O., & Constant, N. (2023). FRMT: A benchmark for few-shot region-aware machine translation. *Transactions of the Association for Computational Linguistics, 11*, 671–685. https://aclanthology.org/2023.tacl-1.39/

Wong, T.-T., & Weng, S.-E. (2026). Context-aware subtitle translation on CPU: Deployment-driven training, evaluation, and latency design. arXiv. https://arxiv.org/abs/2607.09957

Zheng, M., Li, Z., Chen, T., Lv, B., Sun, M., Song, M., Song, J., Huang, H., Wu, D., Wang, H., Song, Y., Chen, Y., & Zhang, G. (2026a). Hy-MT2: A family of fast, efficient and powerful multilingual translation models in the wild. arXiv. https://arxiv.org/abs/2605.22064

Zheng, M., Li, Z., Liu, F., Chen, T., Qu, B., Lv, B., Sun, M., Li, H., Huang, H., Song, J., Wu, D., & Yu, G. (2026b). Hy-MT3: More accurate, robust and practical multilingual translation models in the wild. arXiv. https://arxiv.org/abs/2611.27673

