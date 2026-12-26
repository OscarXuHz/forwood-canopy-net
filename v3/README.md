# Canopy Whorl Night

This is a whorl-only update to Canopy Net v2. It reuses the byte-identical v2 stem CSV and Norway whorls. Use the official FOR-wood v2 archive identified in base/README.md. The same attribution, data terms, exact Python, zlib and CPU library versions apply. No data or weights are included.

On Linux with two allocated idle CPU cores, at least 86 GB free and the exact dependencies in base/joint/requirements.txt, run from the unpacked source root. Substitute your two allocated core numbers for 18,23.

    taskset -c 18,23 bash reproduce.sh /path/to/ST_WhorlDetection_StemEstimation_v2.zip ../new-result

An optional third argument gives a previously reproduced canopy_net_v2.zip. Its SHA-256 is checked. Otherwise the bundled unchanged v2 code rebuilds that control first. Use a new output folder. With the verified control, interrupted fitting resumes using the same third argument and same directory. The candidate is new-result/canopy_whorl_night.zip. Validate its SHA-256, the two matching fits and original stem fingerprint in receipt.json.

The five frozen training folds serve as validation slots for the full fit. Each slot trains three tiny 1D convolutional networks on the other four slots with seeds 2026, 3026 and 4026. Thresholds and minimum distances for Finland and Sweden use training-only out-of-fold probabilities. Inference averages the fifteen networks. Sweden adds geometric peaks. Norway retains the fixed grid. The training and evaluation scripts preserve the original baseline logic. The developer validation summary is validation.json. Its proxy groups are Finnish number blocks and Swedish name prefixes. Only the Norwegian plots are explicit. The equal-spacing comparison was estimated on training folds, so no hidden benchmark score is claimed. The archived protocol.md documents the precommitted selection rules. Only the deployment pipeline is needed for reproduction.

OpenAI Codex assisted implementation, integration and validation. Gemini Neon contributed the original whorl network and diagnostic work. See base/README.md for the original methods, dataset provenance and attribution.
