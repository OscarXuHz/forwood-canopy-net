# Canopy Net v2

This source snapshot generates the two CSV files for the FOR-wood SingleTree Benchmark Challenge.

## Reproduce

Use Linux x86-64, Python 3.12.3, zlib 1.3 and the exact packages in joint/requirements.txt (CPU PyTorch). Obtain ST_WhorlDetection_StemEstimation_v2.zip from the [official v2 dataset](https://zenodo.org/records/24083541) by the authors credited in the record. Respect attribution and share-alike conditions (CC BY-SA 4.0). No data or pretrained weights are redistributed. From the source directory, with dependencies available and assertions enabled, run

    bash run.sh /path/to/ST_WhorlDetection_StemEstimation_v2.zip ../results

Use a fresh output directory outside the source tree. The script fixes seeds, limits numerical libraries to one CPU thread and checks the archive, environment and baseline. The submission is **results/canopy_net_v2.zip**. The Norway-only and original ZIPs are controls. The directory also contains audit.csv with per-tree diagnostics, validation.json with Norway development comparisons, and receipt.json with hashes. Use the top-level entry point. The joint/ directory is a historical snapshot.

## Method and scope

A circle fit and a cylinder tracker estimate stem geometry. The original pipeline predicts diameter from these features and finds whorls using a one-dimensional network and source-specific decoding. Whorl predictions are unchanged. For Norway we combine the original estimates with an independent geometric tracker using a weight fitted on training plots. Outer validation splits hold out plots, with four inner splits for weight selection. The final weight uses all training plots. We chose Norway after inspecting earlier development results.

After seeing the first submission's results we investigated unreliable lower-stem tracking. A new safeguard checks lower-stem support and disagreement between diameter estimates for dense scans. It fits robust log height and diameter relationships and median relative taper curves on official training trees. When a scan fails the check, it searches multiple cross sections for a consistent path of stem centres. If support is insufficient it uses the training prior. The safeguard receives no tree identifier at inference. We did not use platform readings as target values or to fit thresholds. Development comparisons do not establish performance on hidden data.

OpenAI Codex helped implement, integrate and validate the geometry, safeguards and reproducible workflow. Gemini Neon contributed the original whorl network and diagnostic work. We used only official v2 data.
