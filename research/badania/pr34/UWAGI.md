# PR 34, commit adc24cf: findings of four reviews, each checked by a second reviewer

Written by reviewing agents and not edited. Line numbers are those of adc24cf. Refuted findings are left out. Some findings appear in more than one review.

## tests

### tests 0: ffn_net_exporter.py:967 (should fix)

export_hybrid_bundle writes a .multi.aim that can never be compiled: it names an .aimdata file that is not written, with a made-up SHA-256.

Evidence: Line 967: `aimdata_sha = _sha256_hex(b"aimdata:" + bundle_sha.encode("ascii"))`. I exported 4 rule kinds in F32 and BF16 and passed each .multi.aim to the real aim_lang.net.multi.read_multi: 8 of 8 failed with FileNotFoundError for <name>.aimdata. The test does not notice because it uses its own regex checker (_validate_multi_grammar), not read_multi.

Second reviewer: Reproduced: 8 of 8 .multi.aim files (4 rule kinds, F32 and BF16) passed to the real read_multi fail with FileNotFoundError for <name>.aimdata. Line 967 makes the SHA from a string. Only a code comment calls it a placeholder; neither the manifest nor the docs say it. Not a blocker: nothing imports this, and ffn_v2_exporter writes a real .aimdata.

Fix: Write the real .aimdata with its real hash (ffn_v2_exporter._build_aimdata already does this), or stop writing .multi.aim here. Test with read_multi.

### tests 1: ffn_net_exporter.py:893 (should fix)

The .aim files from export_hybrid_bundle do not build for the token table, nor for any rule in BF16. Only F32 constant, rank1_linear and piecewise_2way work.

Evidence: build_net(parse_net(src), {...}) on the exported files: token_F32 gives ValueError 'Lista wag SafeTensors nie odpowiada deklaracjom weight.' (the archive also holds gate_sc, up_sc, down_sc and f_tok_sorted_ids, while the .aim declares only f_tok_table). All 4 BF16 bundles give ValueError 'Niepoprawne wagi SafeTensors.', cause KeyError('BF16'); the .aim declares those weights as f32. The tests only call parse_net on these files, never build_net.

Second reviewer: Reproduced with build_net: F32 constant, rank1_linear and piecewise_2way build. token F32 gives 'Lista wag SafeTensors nie odpowiada deklaracjom weight.' All 4 BF16 bundles give 'Niepoprawne wagi SafeTensors.' with cause KeyError('BF16'), and their .aim declares the weights as f32. The tests only call parse_net on these files. The docs do not state this limit.

Fix: Put only the declared tensors in the file used by the token .aim. For BF16 either emit a form the compiler accepts or refuse the export with a clear error. Add build_net plus an ONNX Runtime comparison for each rule kind and dtype.

### tests 2: ffn_net_exporter.py:1015 (should fix)

On Windows the SHA-256 values in the manifest for .aim and .multi.aim do not match the files on disk.

Evidence: Lines 963 and 979 use write_text(..., encoding="utf-8"), which writes CRLF on Windows, while line 1015 hashes the LF text in memory. For all 8 exported bundles both hashes were False against the file bytes (the .safetensors hash was True). For pw2_F32.aim the file had 34 CRLF, and the hash matched only after replacing CRLF with LF.

Second reviewer: Reproduced on Windows: for all 8 bundles the manifest SHA of .aim and .multi.aim differs from the file bytes, while .safetensors matches. The files hold 9 to 36 CRLF (pw2_F32.aim has 34). Cause: write_text on lines 963 and 979, but the hash on line 1015 is of the LF text. Windows only, and no code in the folder reads these hashes back.

Fix: Use write_bytes(src.encode('utf-8')) or newline='\n', hash the written bytes, and add a test that compares the manifest with the files. ffn_v2_exporter also writes its .aim texts with write_text.

### tests 3: test_ffn_net_exporter.py:214 (should fix)

The tests do not check the weight values that the first exporter writes, so a bundle with wrong weights passes.

Evidence: Three separate faults in export_hybrid_bundle survived both test_ffn_net_exporter.py and test_ffn_v2.py: up_sc filled from w_gate, down_sc multiplied by 0, and f_mu_lo and f_mu_hi swapped. The test reads the tensors back but compares only dtype and number of dimensions; its numeric check evaluates the original rule, not the exported file.

Second reviewer: Reproduced in a private copy: up_sc taken from w_gate, down_sc times 0, and f_mu_lo filled from mu_hi each leave test_ffn_net_exporter and test_ffn_v2 at OK. The test reads the tensors back but checks only dtype and number of dimensions; the numeric check evaluates the original rule.

Fix: Compare the tensors read back with the source slices, and run the built network against comp.forward(x) + rule(x).

### tests 4: ffn_v2_controls.py:130 (should fix)

The 'iso-energy' rescaling of random groups has no effect in this module. Recovery is a ratio of MSEs and the fit scales with its target, so the control equals plain random groups without energy matching.

Evidence: I ran evaluate_unique_outlier_controls with `alpha = rms_s / rms_r` and with `alpha = 1.0`. The real scales were 82 to 201, yet the 20 recoveries differed by at most 3.3e-16 (rank-2) and 6.7e-16 (4-way), with the same verdict. The fault 'alpha = 1.0' also passes all tests. The docstring and RAPORT.md section 1 point 3 present this as a control with matched energy. Whether the KL-based iso20 column in RAPORT 2.2 has the same problem cannot be checked, because the code of that cloud run is not in the folder.

Second reviewer: Reproduced: with alpha = rms_s/rms_r (scales 77 to 167 on my data) and alpha = 1.0 the 20 recoveries differ by at most 6.7e-16 (rank-2) and 5.6e-16 (4-way), with the same verdict; test_ffn_v2 also passes with alpha = 1.0. It follows from the maths: the ridge fit is linear in Y and the recovery is a ratio of MSEs. The random-group control itself stays valid, so the fault is the claim of energy matching, not a wrong verdict. The remark about the KL-based iso20 column is only an open question, as the reviewer says.

Fix: Describe it as 'random groups, energy not matched', or use a measure that depends on energy (for example absolute error or KL after inserting the scaled output). Add the code that produced the iso20 and rtrig20 columns.

### tests 5: test_ffn_controls.py:330 (should fix)

Key gates of the control protocol can be removed or broken without any test failing.

Evidence: Each of these faults in ffn_controls.py, planted alone, survived test_ffn_controls.py and test_ffn_net_exporter.py: (a) line 2424, the 80% threshold for recovery vs mean in KL not applied; (b) the random-group control always beaten for KL; (c) the 0.10 margin over random groups removed for both metrics; (d) _beats() returns True for all three foreign controls; (e) KL direction reversed at line 191; (f) the position-0 mean ignored in calib_mean; (g) replay_ok always True. KL is the primary metric in most of the positive canaries and in the report.

Second reviewer: Reproduced: all 7 faults (80% KL threshold off, random KL control always beaten, margin removed, foreign controls always beaten, KL direction reversed, position-0 mean ignored, replay_ok always True), planted one at a time, leave test_ffn_controls (13 tests) and test_ffn_net_exporter at OK. The code itself is correct as read; this is a gap in the tests of the main protocol.

Fix: Add one negative case per gate with primary_metric='kl' where only that gate rejects (recovery between 0.5 and 0.8, a foreign rule that wins, a random group that wins, a margin below 0.10, a broken replay), plus a hand-computed value for KL and for calib_mean at position 0.

### tests 6: test_ffn_v2.py:181 (should fix)

The v2 control test does not notice a rule fitted on the held-out data, nor a removed random-group gate.

Evidence: In ffn_v2_controls.py, `rule_s = fit_fn(Xb, y_s_b, None)` (line 113, fitting on stage B) passes all 4 tests, and so does `ok_iso = True` (line 161). The null case asserts only assertNotEqual(verdict, 'PASSED'), so one remaining gate is enough to hide the loss of another.

Second reviewer: Reproduced: fitting rule_s on stage B and ok_iso = True both leave test_ffn_v2 at OK. As a check on my method, ok_trigger = True does fail the test, so only the trigger gate is covered. The null case asserts only assertNotEqual(verdict, 'PASSED').

Fix: Use a recording fit_fn that asserts it only ever receives stage A arrays. Assert the exact failure_reasons in the null case, and add a case that only the random groups reject.

### tests 7: test_ffn_v2.py:38 (should fix)

The quality of fit_piecewise_4way_2gate is not tested at all, although RAPORT.md 2.2 names it as the main family for k = 4, 8 and 16.

Evidence: Two faults survived: fitting one global rule in all four regions (gates ignored) and returning zeros for every c, V and U. The only use in the tests fits random noise and then checks that the exported net agrees with the same fitted rule.

Second reviewer: Reproduced: one global fit for all four regions, and zero c, V and U, both leave test_ffn_v2 at OK. The only use in the tests fits random noise and compares the export with the same fitted rule. piecewise_rank2 does have a planted recovery test, and RAPORT 2.2 lists the 4-way rule as the main family for k = 4, 8, 16.

Fix: Add a planted two-gate, four-region target and require near-exact recovery on fresh points, as is already done for piecewise_rank2.

### tests 8: test_ffn_v2.py:163 (minor)

Much of the byte accounting is not tested, including a family whose k_min is listed in PROJEKT.md.

Evidence: Survived in v2_rule_byte_budget: pos0 affine counted as 3d instead of 4d, threshold_rank1 counted as d with no scalars instead of 5d + 8, token table counted as d with no rows or IDs. Survived in ffn_aim_proto.bytes_added: affine gate with r*d instead of 2*r*d (line 1539), constant gate with d instead of 2d (line 1556). The v2 test covers only pos0 constant, rank-2 and 4-way; the table test in test_ffn_aim_proto.py only checks k_min against the same function's own total.

Second reviewer: Reproduced: all 5 accounting faults (pos0 affine 3d, threshold_rank1 d, token table d, affine gate r*d, constant gate d) survive the relevant test files. Lowered to minor: the present formulas are correct as read, they are simple, and they agree with the layout the exporter writes; only test coverage is missing.

Fix: Assert literal byte totals and k_min for every family, and compare them with the real size of the exported tensors.

### tests 9: PROJEKT.md:25 (minor)

The table row for threshold_rank1 (piecewise_2way) does not match the code: it gives 7d + 4 B and k_min 3, while the code counts 5d + 8 B and k_min 2.

Evidence: PROJEKT.md line 25: '`threshold_rank1` (`piecewise_2way`, `7d + 4 B`) | `8 068 B` | `8 324 B` | **3**'. v2_rule_byte_budget(576, 1536, {'family': 'threshold_rank1'}) returns payload 5768, total 6024, k_min 2. The listed numbers are those of piecewise_rank2 with rank=1 (8068, 8324, 3). The exporter writes 5 vectors and 2 scalars for this family.

Second reviewer: Reproduced: v2_rule_byte_budget for threshold_rank1 gives payload 5768, total 6024, k_min 2, while PROJEKT.md line 25 says 7d + 4 B, 8068, 8324, 3. The table numbers fit the piecewise_rank2 formula with rank 1: (3+4)*576*2+4 = 8068. Documentation error on the cautious side.

Fix: Correct the row to 5d + 8 B = 5 768 B, 6 024 B, k_min 2, or rename it to piecewise rank-1 with a linear part in both branches.

### tests 10: test_ffn_attn_bridge.py:70 (minor)

The results on the 30 layers and the 270 heads are not tested for anyone without private archives, and one optional check disappears without being reported as a skip.

Evidence: With build_30layer_bridge and classify_270_heads both changed to `raise RuntimeError`, test_ffn_attn_bridge.py still ends 'OK (skipped=3)'. In test_attn_proportions.py line 224, `if CODEX_DEBUGGER_ROOT.exists():` omits Case 3 (comparison with AddressSet) while the test is reported as ok, so the 4 skips understate what was not run. PROJEKT.md line 3 calls the package 'samowystarczalny, reprodukowalny'.

Second reviewer: Reproduced: with build_30layer_bridge and classify_270_heads both raising RuntimeError, test_ffn_attn_bridge still ends OK with its usual skips. Case 3 in test_attn_proportions sits behind 'if CODEX_DEBUGGER_ROOT.exists()' and the test is reported 'ok' without the archive. Partly documented: the last paragraph of PROJEKT.md says tests that need external archives are skipped, but the silent Case 3 contradicts 'czysto się pomijają', and RAPORT.md does not say that the 30-layer and 270-head numbers need private archives.

Fix: Add a small synthetic bundle that exercises both functions, turn Case 3 into its own test with skipTest, and say in PROJEKT.md and RAPORT.md that these numbers need archives that are not in the repository.

### tests 11: RAPORT.md:106 (minor)

The report says 7 test files but lists 6, and the folder has 6. It also does not mention the 4 skipped tests.

Evidence: Line 106: 'Wszystkie `7` plików testowych (`test_ffn_aim_proto.py`, `test_ffn_controls.py`, `test_ffn_net_exporter.py`, `test_ffn_v2.py`, `test_attn_proportions.py`, `test_ffn_attn_bridge.py`) przechodzą'. My run: 66 tests in 6 files, OK (skipped=4).

Second reviewer: Confirmed: RAPORT.md line 106 says 7 files and lists 6, and the folder has 6 test files. My runs gave 13+7+4+22+14+6 = 66 tests, all OK, with 4 skipped (1 + 3). The report does not mention the skips.

Fix: Write '6 plików, 66 testów, 4 pominięte bez archiwów'.

## method

### method 0: ffn_v2_controls.py:130 (blocker)

The 'iso-energy' control does nothing. Each random group is multiplied by alpha = rms_s/rms_r, then refitted and scored with 1 - MSE/MSE_mean. That score does not change when the target is rescaled, and the fits are linear in Y, so alpha cancels. The result is the plain unmatched random-group control. The module docstring, PROJEKT.md and RAPORT.md (sections 1 and 2.2) say it solves `insufficient_matched_controls` for loud outliers by matching energy. This function matches nothing.

Evidence: rev34_method/a_v2.py: the writes of S were scaled by 1e-3, 1 and 1e3, so alpha went from about 0.0006 to about 1200. The 20 iso scores are the same each time (largest difference 1.7e-14, iso max 0.42827 in all three). Leaving out the rescaling gives the same scores (difference 3.3e-16).

Second reviewer: Reproduced. With S scaled by 1e-3, 1 and 1e3, alpha goes from 0.0006 to 1244, but the 20 iso scores differ by at most 1.7e-14. They equal the scores with no rescaling to 3.3e-16. Lines 130-135 scale both the target and the baseline deviation, and the fit is linear in Y, so alpha cancels. The docstring (lines 1-6), PROJEKT.md line 12 and RAPORT.md line 14 present this as the thing that solves `insufficient_matched_controls`, which is false for this code. The report's PASS_ISO_80 figures are KL based, and no code for them is in the folder (the name occurs only in RAPORT.md). The random-group comparison itself still works, as an unmatched control. Correcting the wording, or adding the KL version, is enough.

Fix: Score the rescaled deficit where scale matters, as KL/NLL in the full model after the downstream RMSNorm, or match groups on real activity and concentration. Otherwise rename it to 'random groups, not energy matched' and remove the claim from the docstring, PROJEKT.md and RAPORT.md. If the cloud run used a different, KL-based script, say so and include that code.

### method 1: ffn_v2_controls.py:115 (should fix)

False PASSED from a position-0 artefact. The baseline is one pooled Stage-A mean, with no position input and no separate pos0 mean (v1 has `separate_pos0_calib`). If a group writes a large constant at pos 0 and unpredictable values elsewhere, the rule only has to detect pos 0 to reach over 94% 'recovery'. The report itself describes such groups (L11, L28, L29).

Evidence: rev34_method/d_v2.py, d=16 and d=64, sequence length 8, h=50 at pos 0 and pure noise at pos>=1, rule DirectionalGateReplacement rank1: 9 of 9 runs give PASSED with recovery 0.942-0.979. Against a baseline with separate pos0 and rest means, the same predictions score -0.20 to -5.03, worse than the constant. With piecewise_rank2 and three trigger quantiles (b_v2.py) four runs were stopped by the random-trigger check, so the result depends on the rule family.

Second reviewer: Reproduced: 9 of 9 constructed cases give PASSED with recovery 0.942-0.979, while the same predictions score -0.20 to -5.03 against separate pos0/rest means. The function takes no positions and documents no such limit, although v1 has `separate_pos0_calib`. Lowered from blocker for three reasons. The input is constructed. With piecewise_rank2 the trigger check stopped all 4 cases. The report does not use this function for the pos0 groups (L11/L28/L29 go through a separate `if pos == 0` experiment with pos0 and pos>=1 KL split), and it describes L23 as a pos>=1 content group.

Fix: Take positions as an argument, use separate pos0/rest means as in v1, and require the threshold on pos>=1 separately. Add this case as a negative test.

### method 2: ffn_v2_controls.py:119 (should fix)

The random groups are an unfair control for a group with one dominant neuron. A random k-group spreads its energy over about k neurons, so a low-rank rule fits it badly. A group with one loud neuron is almost rank 1 and is easier to fit, even when the neuron is ordinary. 'Beats 20/20 iso groups' then measures concentration, not a readable function. The report's L23 rows look like this case: the KL of the mean replacement is almost the same for k=4, 8, 16 and 32 (1.43e-1, 1.43e-1, 1.43e-1, 1.47e-1).

Evidence: rev34_method/d_v2.py: random SwiGLU layer with nothing planted, S = one random neuron scaled x100 plus 3 quiet ones. S passes the iso-energy check in 40 of 40 cases, and one case (neuron 16) is fully PASSED: recovery 0.836, iso max 0.37, random-trigger max 0.411. In b_v2.py, over 12 other layers, S beats the iso maximum in 0 of 12 cases before scaling and 10 of 12 after x100.

Second reviewer: Reproduced and strengthened with my own control. An ordinary random neuron scaled x100 plus 3 quiet ones beats all 20 plain random groups in 40 of 40 cases. When one neuron in each control group is also scaled x100, so that concentration matches, it beats them in only 2 of 40. So the iso check mostly measures concentration. The 80% threshold still rejects 39 of the 40, so full false passes are rare (neuron 16 only). That L23 is such a case is an inference from the flat KL(mean) values, not shown.

Fix: Match controls on energy concentration as well (participation ratio, or the same per-neuron energy profile), or compare the dominant neuron with other single neurons. Report the effective number of neurons of S beside the verdict, and do not present 20/20 as evidence of a special function.

### method 3: ffn_controls.py:1715 (should fix)

Wrong recovery formula for NLL. `_safe_recovery` uses the signed delta NLL, so a replacement that changes the model but lowers the NLL by chance scores above 100%. A poor random rule can then beat a good rule, and with primary_metric='nll' the error is not bounded from above. The folder's own positive canary 1a is REJECTED under the default metric 'both' for this reason. Its PASS tests use primary_metric='kl'.

Evidence: rev34_method/e_v1.py, canary 1a, seed 42, metric 'both': S has KL recovery 0.910 and NLL recovery 1.044. Random group R1 has KL recovery only 0.309 but NLL recovery 1.058 (delta NLL -0.00061), so the verdict is REJECTED with did_not_beat_matched_random_groups. test_ffn_controls.py lines 930-948 fixes this rejection as the expected result.

Second reviewer: Reproduced on canary 1a: random group R1 has KL recovery 0.309 but NLL recovery 1.058, because its delta NLL is negative. It beats S (KL 0.910, NLL 1.044), so the verdict is REJECTED under the default metric 'both' and under 'nll'. test_ffn_controls.py lines 930-948 fix this rejection on purpose, but that only documents the strict comparison and does not justify the signed formula. The shown effect is a false rejection. I found no false PASS: with other seeds the NLL recovery also exceeded 1 (1.16), but the other gates rejected those runs.

Fix: Use the absolute delta NLL (or the mean absolute per-token change) in the recovery, or cap it at 1. Alternatively decide on KL only and report NLL as information. Then canary 1a should pass under the default metric.

### method 4: ffn_controls.py:1703 (minor)

The A/B leak check finds only identical full rows or identical seq[:-1]. The model is causal, so two sequences that share a long prefix have bit-identical activations on that prefix. Stage B can therefore be almost all fitted data and still be accepted as held out.

Evidence: rev34_method/e_v1.py: Stage B = Stage A with only the token at position T-2 changed. `verify_stage_a_lock` accepts it and the verdict is PASS (KL recovery 0.958), while 90.9% of the 660 Stage-B activation rows are bit-identical to Stage-A rows.

Second reviewer: Reproduced: Stage B made from Stage A with only token T-2 changed is accepted and gives PASS (KL recovery 0.958), with 90.9% of the 660 activation rows bit-identical. Lowered because the I/O schema states exactly what is checked (full rows and seq[:-1] unique), and the case needs a deliberately near-duplicate split. It is a gap in the leak guard. Nothing shows that it affected a reported result.

Fix: Hash every prefix seq[:t+1] of both splits. Refuse the run, or drop the shared positions, when the overlap is more than trivial (short prefixes such as the first token can be allowed). Write the overlap share in the report.

### method 5: ffn_controls.py:2486 (should fix)

PROJEKT.md calls `unseen_id` one of the 5 strict controls. In the code it is only a printed statistic that never enters `failure_reasons`, and the changed-context figures are not checked either. A rule that fails on every unseen token gets PASS, and so does a run with no unseen tokens.

Evidence: rev34_method/h_v1.py, canary 1b with the unseen token 23 given the embedding of trigger token 1, primary_metric='kl', 5, 8 or 12 unseen positions: PASS each time (KL recovery 0.962, 0.939, 0.910), while the MSE on unseen IDs is about 2430 against 0.053 on seen ones and the recovery on unseen IDs is -0.24, worse than the mean. Canary 1a gives PASS with 0 unseen positions and unseen_id_mse=None. With metric 'both' the same unseen cases were REJECTED, but for the random-group check, not for unseen IDs.

Second reviewer: Reproduced: PASS with 12, 8 and 5 unseen positions while the recovery on unseen IDs is about -0.24 and the MSE is about 2420-2450 against 0.053 on seen IDs. Canary 1a passes with 0 unseen positions. In the code, `token_context_audit` is only copied into the report and no entry of `failure_reasons` uses it. PROJEKT.md line 8 lists `unseen_id` among the 5 controls of the 'strict protocol'. Either a gate or a corrected sentence is needed.

Fix: Add a gate: a minimum number of unseen and changed-context positions, and recovery against the mean on them above a locked threshold, otherwise `insufficient_signal`. If it stays informational, correct PROJEKT.md.

### method 6: ffn_controls.py:1469 (minor)

`aim_params_override` and `forced_group_s` accept a rule or group made from Stage-B data, and nothing in the lock or report shows it. The override is not recorded, the top-level `discovery_mode` still names the automatic mode, and `random_fit_same_budget` is always written as True, although the override may come from another rule family or budget. The SHA-256 lock then certifies a leaked rule as fitted on Stage A.

Evidence: rev34_method/e_v1.py: a rule fitted on Stage B and passed as the override gives PASS (KL recovery 0.945 against 0.910 for the honest fit). The lock says discovery_mode='rank1_write' and the report says random_fit_same_budget=True. No key in the lock, report, metadata or frozen_params mentions an override; only the nested s_discovery says 'forced'.

Second reviewer: Reproduced: a rule fitted on Stage B and passed as `aim_params_override` gives PASS (0.945). No key in the lock or report mentions an override, and `random_fit_same_budget` is the constant True (line 1544). Lowered because the code comments describe these parameters as test hooks ('explicit test override', 'Caller-supplied Stage-A rule'), a forced group is recorded as s_discovery.discovery_mode='forced', and misuse needs a deliberate act by the caller. Recording the source of the rule is a small, useful fix.

Fix: Store `aim_params_source` ('stage_a_fit' or 'override') and the forced flags in the lock and the report. Set `random_fit_same_budget` from the real families and sizes, and do not return a plain PASS for an override outside tests.

### method 7: ffn_controls.py:2430 (should fix)

One valid random control is enough for a PASS. Degenerate controls are dropped, and the gate only asks that the remaining list is not empty. v2 has the same gap (`if not iso_recs`, line 152). `assert_sop_thresholds` also checks only two of the ten settings, so the 'SOP' mode accepts a configuration with the other gates switched off.

Evidence: rev34_method/e_v1.py: num_controls=1 with PROTOCOL_THRESHOLDS_80 gives PASS. rev34_method/b_v2.py: a layer where only one neuron outside S is active gives PASSED with n_requested=20, n_valid=1. `assert_sop_thresholds` accepted require_controls_matched=False, margin 0, replay_tol=1e9 and zero minimum deficits.

Second reviewer: Reproduced: num_controls=1 gives PASS with the 80% thresholds, and v2 gives PASSED with n_requested=20 and n_valid=1. `assert_sop_thresholds` accepts the other gates switched off, although its own docstring promises '>= 0.50 vs zero hard gate' and it never checks that. Mitigation: the valid counts are written in the report, and by default v1 requires all requested controls to be matched. Only degenerate ones are dropped silently from the gate.

Fix: Require a minimum number of valid controls (for example all 4 in v1 and at least 19 of 20 in v2), otherwise return insufficient_matched_controls. Make assert_sop_thresholds check every field against PROTOCOL_THRESHOLDS_80.

### method 8: RAPORT.md:42 (should fix)

The byte savings in the L23 table do not match the folder's own calculator, and the table mixes conventions. The 4-way rows imply a cost of 19144 B; PROJEKT.md and `v2_rule_byte_budget` give 16392 B. The rank-2 rule costs 12932 B in the k=4 row but 14372 B in the k=32 row, although its size does not depend on k. The calib_mean figure (+109440 B) leaves out the 256 B header that the calculator adds. PROJEKT.md line 25 also gives threshold_rank1 as 7d+4 = 8068 B with k_min 3, while the code counts 5d+8 = 5768 B with k_min 2.

Evidence: rev34_method/c_proto.py: net savings for k=4/8/16/32 are -2568/11256/38904/94200 B (4-way) and 892/14716/42364/97660 B (rank 2). The report has -5320/+8504/+36152 for 4-way and +892 (k=4) and +96220 (k=32) for rank 2. The report's 4-way and k=32 numbers are too low, so the error is against its own claim.

Second reviewer: Confirmed by recomputing. The 4-way rows imply a cost of 19144 B, against 16392 B in PROJEKT.md and `v2_rule_byte_budget`. The rank-2 rule implies 12932 B at k=4 but 14372 B at k=32. calib_mean implies 1152 B, so it has no 256 B header. PROJEKT.md gives threshold_rank1 as 7d+4 and k_min 3, while the code counts 5d+8 (5768 B) and k_min 2. The errors understate the savings, and no sign or verdict changes. The published numbers are still inconsistent and unexplained.

Fix: Recompute the table with `v2_rule_byte_budget`, or state what the extra 2752 B and 1440 B are. Use one header convention in all rows and correct the threshold_rank1 row in PROJEKT.md.

### method 9: ffn_aim_proto.py:668 (minor)

`TokenLookupReplacement.fit` with default arguments gives unseen tokens a zero vector, not the mean. When `selected_ids` is not given, every calibration token is selected, no background rows remain, and the baseline becomes zeros. The class describes the baseline as 'fallback/mean vector'. For an unseen token the group is simply deleted.

Evidence: rev34_method/c_proto.py: y = 5 + small noise, 20 token IDs. The output for unseen ID 99 is [0, 0, 0, ...] while the data mean is about 4.99. Recovery against the mean on unseen tokens is -2968.

Second reviewer: Reproduced: with default arguments an unseen ID gives [0, 0, 0] while the data mean is about 4.99, and the recovery is -2968. The field comment calls baseline the 'fallback/mean vector', so the zero fallback contradicts it. Lowered because no other module in the folder calls this class, every `fit` call in the tests passes `selected_ids`, and ffn_controls uses its own `fit_rule`. No reported result depends on it.

Fix: Use ys.mean(axis=0) as the baseline when there are no background rows, and add a test for an unseen ID with the default arguments.

### method 10: ffn_aim_proto.py:363 (minor)

`_row_min_cos` skips every row where one side is zero or NaN, and returns 1.0 when no row is left. A replacement that outputs nothing is therefore reported with a perfect worst-case cosine.

Evidence: rev34_method/c_proto.py: compare_three_way with f_S = 0 gives f_S_error.min_cos = 1.0 (rel_l2 = 1.0). With 40 of 50 rows zeroed, min_cos = 0.9999999999999998. With one NaN row in FP64, min_cos is also about 1.0.

Second reviewer: Reproduced: f_S=0 gives min_cos 1.0, 40 of 50 zero rows give 0.9999999999999998, and one NaN row in FP64 gives about 1.0. The code skips rows with denom not > 0 and returns 1.0 when none is left. rel_l2 is reported next to it and shows the error for the zero case (1.0), so minor is right.

Fix: Count a row as cosine 1 only if both sides are zero, as 0 if exactly one side is zero, and return NaN or raise an error for non-finite rows.

### method 11: ffn_aim_proto.py:1062 (minor)

The fallback in `DirectionalGateReplacement.fit` always builds its mask with `>`, whatever `op` is. For op='>=' and a trigger active in less than 10% of samples, the saved rule applies the rare branch to every sample.

Evidence: rev34_method/c_proto.py: trigger active in 5% of 1000 samples, constant mode. R2 on the fit data is 1.0 for op='>' and -19.0 for op='>='. With a 20% trigger both give 1.0.

Second reviewer: Reproduced: with a trigger active in 5% of samples, R2 on the fit data is 1.0 for '>' and -19.0 for '>='. With a 20% trigger both give 1.0. The fallback line `mask = (Xa @ uc) > t` ignores `op`, which is then saved in the object. It is reached only when no quantile threshold splits the data and op is not the default, so minor is right. '<' also loses the fit in the same case (-0.053).

Fix: Use the same comparison function as in the main loop and add midpoints between distinct scores to the tau grid. If no threshold separates the data, return a constant rule.

### method 12: ffn_v2_controls.py:48 (minor)

Group indices are not checked in v2. Negative indices select the real neurons through NumPy, but the exclusion set keeps the negative numbers, so the random controls can contain the real group. Duplicate indices count the same neuron twice.

Evidence: rev34_method/a_v2.py: for H=128 and S=[-1,-2,-3,-4] (neurons 124-127), two of the 20 control groups contain neurons 125 and 124. S=[5,5] gives RMS 0.1135 against 0.0567 for S=[5].

Second reviewer: Reproduced: for S=[-1,-2,-3,-4] and H=128, two control groups contain the real neurons 125 and 124. S=[5,5] gives RMS 0.1135 against 0.0567 for S=[5]. Neither v2 function validates the indices, while ffn_aim_proto has `_validate_group_indices`. It needs wrong caller input, so minor is right.

Fix: Call `_validate_group_indices` from ffn_aim_proto at the start of both v2 functions.

## exporter-and-attention

### exporter-and-attention 0: ffn_net_exporter.py:967 (should fix)

Every .multi.aim written by export_hybrid_bundle is unusable. It names a `<name>.aimdata` file that the exporter never creates, and its sha256 is invented: a hash of the text 'aimdata:' plus the safetensors hash. Nothing in the returned manifest says so; only a code comment calls it a placeholder. The test hides this because `_validate_multi_grammar` is a regex check and never calls read_multi.

Evidence: Code: `aimdata_sha = _sha256_hex(b"aimdata:" + bundle_sha.encode("ascii"))`. I exported constant, token_table, rank1_linear and piecewise_2way at seq_len 1, and the first three also at seq_len 4, each in F32 and BF16. aim_lang.net.multi.read_multi failed on all 14 files with FileNotFoundError for `<name>.aimdata`.

Second reviewer: Confirmed by rerun: read_multi failed with FileNotFoundError for <name>.aimdata on all 14 exported bundles, and 'aimdata' does not appear in the returned manifest. The sha256 is a hash of b'aimdata:'+bundle_sha; only a code comment says 'placeholder'. Not a blocker: nothing imports this module, the .aim output works for 3 of 4 rules in F32, and the ONNX Runtime claims in RAPORT.md refer to ffn_v2_exporter, which writes a real .aimdata.

Fix: Write the real .aimdata and its real SHA-256, as ffn_v2_exporter._build_aimdata does, or stop emitting .multi.aim from this module. Replace the regex check in the test with read_multi plus an ONNX Runtime run.

### exporter-and-attention 1: ffn_v2_exporter.py:677 (should fix)

compile_and_export_if_net silently drops `w_0` and `v_0` of a pos0_beacon_branch rule (the affine variant, a claimed rule kind). It emits `if pos == 0 { f_c0 } else { f_crest }`, so the network gives wrong numbers at position 0 with no error. eval_v2_rule and compile_and_export_multi both handle these fields.

Evidence: Synthetic affine rule, d=16, pos=0: the compiled if-net differs from eval_v2_rule by max_abs 9.30 and rel_l2 0.50. The model's only input is ['pos_f32'], so x cannot be used. The existing test covers only the constant variant.

Second reviewer: Confirmed by rerun with my own affine rule (d=16, pos=0): the only input is ['pos_f32'], there is no error, and the output differs from eval_v2_rule by max_abs 5.26, rel_l2 0.35. The code reads only c_0 and c_rest, while the docstring says it supports pos0_beacon_branch. The fault is silent, but the multi path handles the affine rule and is tested, and this is isolated research code, so should fix rather than blocker. A ValueError is enough.

Fix: Raise ValueError when w_0 or v_0 is present, or emit the affine branch through the multi path, which has both x and pos. Add a test for the affine rule.

### exporter-and-attention 2: ffn_net_exporter.py:696 (should fix)

The .aim file for token_table never compiles. The .safetensors also holds gate_sc, up_sc, down_sc and f_tok_sorted_ids, which the program does not declare. The program is also only a table lookup: it returns y_s and omits the residual MLP, so even if it compiled it would not be the hybrid layer that the bundle is described as.

Evidence: build_net(parse_net(.aim)) on the F32 bundle at seq_len 1 and 4 gives `ValueError: Lista wag SafeTensors nie odpowiada deklaracjom weight.` The emitted text is `net token_table_F32_1(tok_idx: [i64; 1]) -> [f32; 1, 16] { let y_s = gather(f_tok_table, tok_idx, axis=0) return y_s }`. The test only parses the text and never builds it.

Second reviewer: Confirmed: build_net on the F32 token_table .aim at seq_len 1 and 4 gives 'Lista wag SafeTensors nie odpowiada deklaracjom weight.' The lookup-only form is intended (code comment 'standalone lookup sub-net'), but the file still cannot compile with the .safetensors it names, and the test only parses it.

Fix: Put the lookup table in its own .safetensors and label the file as the lookup part only, or refuse .aim for token_table and use the two-input multi form. Build the .aim in the test.

### exporter-and-attention 3: ffn_net_exporter.py:628 (should fix)

storage_dtype="BF16" produces bundles that cannot be compiled. The weights are stored as BF16, but both programs declare them as f32, and aim_lang `net` rejects the file. The v2 exporter always writes F32. So no exported artifact that runs has the BF16 byte savings given in RAPORT.md and PROJEKT.md.

Evidence: All BF16 .aim exports (constant, token_table, rank1_linear and piecewise_2way at seq_len 1, the first three also at seq_len 4) fail in build_net with `ValueError: Niepoprawne wagi SafeTensors.` The same constant, rank1_linear and piecewise_2way rules in F32 compile and match the reference to below 1e-6. The BF16 test only reads the safetensors back. In ffn_v2_exporter, `_make_init` supports only FLOAT and INT64.

Second reviewer: Confirmed: all 7 BF16 .aim exports fail in build_net with 'Niepoprawne wagi SafeTensors.', while constant, rank1_linear and piecewise_2way in F32 compile and match the reference to 3.6e-7. The emitters always write f32 declarations and v2 _make_init accepts only FLOAT and INT64. So the BF16 byte savings are calculated, not taken from a runnable exported file.

Fix: Emit bf16 weights plus Cast in the multi form and run them in ONNX Runtime, or reject BF16 in this exporter. State in the report that the BF16 savings are calculated and not measured on an exported, runnable file.

### exporter-and-attention 4: ffn_net_exporter.py:758 (minor)

The multi program for the constant rule is wrong for seq_len > 1. `Identity(f_mu)` has shape [1, d], but the output y_s is declared as [seq_len, d]. This stays hidden behind the missing .aimdata.

Evidence: I supplied a real .aimdata for the text from `_emit_aim_multi_source`. With seq_len=1 it compiles and runs. With seq_len=4 read_multi raises `ValueError: Niezgodny kształt tensora 'y_s' w deklaracji i grafie ONNX.`

Second reviewer: Confirmed with a real .aimdata supplied: seq_len=1 compiles, seq_len=4 raises 'Niezgodny kształt tensora 'y_s' w deklaracji i grafie ONNX.' It fails loudly and cannot be reached until finding 0 is fixed, so minor, but it must be fixed together with it.

Fix: Use Expand with the target shape, as ffn_v2_exporter does for the same rule.

### exporter-and-attention 5: ffn_v2_exporter.py:453 (minor)

compile_and_export_multi does not check that w_up and w_down have the same shape as w_gate. Matrices with a different number of neurons are accepted, and wrong columns are silently picked. export_hybrid_bundle in the first exporter does have this check.

Evidence: With w_gate (16, 48), passing w_up (16, 96) or w_down (16, 96) exported without an error. Passing w_up (16, 49) with one extra leading column also exported, and y_total was wrong with rel_l2 = 1.24 against the reference.

Second reviewer: Confirmed: w_up or w_down of shape (16,96) is accepted, and w_up (16,49) with an extra leading column exports with y_total rel_l2 1.41 and no error. In my (16,96) cases the result was still correct, because the first 48 columns were the right ones. It needs inconsistent caller input, so this is missing validation, not a wrong result on valid data.

Fix: Add the check from ffn_net_exporter.py line 860: `w_gate.ndim != 2 or w_up.shape != w_gate.shape or w_down.shape != w_gate.shape` -> ValueError.

### exporter-and-attention 6: ffn_v2_exporter.py:497 (should fix)

The v2 token_table export loses the token IDs. The program takes `tok_idx` (a table row), but the sorted ID list that maps a raw token to a row is not in the .aimdata, the .aim text or the returned dict. A user who feeds raw token IDs gets wrong rows or an index error. The exported files alone do not define the rule.

Evidence: Initializers in the exported tt.aimdata: ['gate_sc', 'up_sc', 'down_sc', 'f_tok_table']. The result keys hold no IDs and no mapping. The test passes only because it rebuilds SortedTokenMapper([3, 7, 12]) by hand.

Second reviewer: Confirmed: initializers are only gate_sc, up_sc, down_sc, f_tok_table; the result keys and the .aim text contain no token IDs. _normalize_rule also re-sorts the rows and puts the fallback in row 0, so even the caller's own table order does not give the row numbers. The first exporter does store f_tok_sorted_ids; v2 drops it.

Fix: Compute the row inside the program (Equal with the ID list, then ArgMax and the fallback row), or at least write the sorted IDs and the fallback index to a manifest and return them.

### exporter-and-attention 7: RAPORT.md:24 (should fix)

The report says the joint diagnostic 'czysto rozróżnia bliźniaki o bitowo identycznej uwadze (`L18.H6` sink no-op vs `L18.H8` stały bias)'. These two heads do not have identical attention, in the synthetic data or in the archive values that the tests expect. The head with identical attention is an invented third head (stored as layer 18, head 7) whose output projection was built by hand. The separation is shown on synthetic data only.

Evidence: build_synthetic_l18_g2_twins(): attention of H6 equal to H8 -> False (first mass 0.89 vs 0.9999). Attention of H6 equal to the third head (18, 7) -> True. The test for real archives also expects different values: L18_H6 first_attn_mean > 0.88 and L18_H8 > 0.999.

Second reviewer: Confirmed by run: H6 attention equals H8 -> False (0.89 against 0.9999); H6 equals the third synthetic head, recorded as (18,7) -> True. The docstring in build_synthetic_l18_g2_twins states this correctly, and the archive test expects >0.88 against >0.999. RAPORT.md line 24 names L18.H6 and L18.H8 as the twins with bit-identical attention, which is false.

Fix: Write that the identical-attention twin is a synthetic head with an artificial O projection, and that the real L18.H6 and L18.H8 already differ in attention mass.

### exporter-and-attention 8: RAPORT.md:13 (minor)

The fall of `||V_0||/RMS||V_q||` (0.95-2.39 in L11, 0.23-0.41 in L12, 0.0446 in L23) looks like a mislabelled quantity. The bridge code computes no such ratio from the archives. What it computes per layer is `post_o_rho_lo` = |1 - r|, a lower bound on a different ratio, ||O_h V_0||/RMS||O_h z||. A small lower bound does not show that the ratio is small. I could not confirm the source of the numbers, because the archives are not in the PR.

Evidence: v0_over_rms_vq is computed only in compute_post_o_v0_record, which the folder calls only on the synthetic twins. The archive test expects L11_post_o_rho_lo_med > 1.5, L12 < 0.35 and L23 < 0.05, which fits the report's numbers. triangle_norm_ratio_bounds(1.0446) returns (0.0446, 2.0446), so the true ratio could be up to 2.04.

Second reviewer: Partly shown. The PR has no code that computes ||V_0||/RMS||V_q|| from archives: v0_over_rms_vq is filled only in compute_post_o_v0_record, used on synthetic twins. The archive test checks the same L11 -> L12 -> L23 fall under the comment 'post-O triangle lower-bound collapse', with limits that fit the three reported numbers, and 0.0446 as a lower bound allows up to 2.0446. That the report mislabels this quantity is likely but not proven without the archives, so it is a question to the author: give the source or correct the label.

Fix: Check the source of the three numbers. If they are the triangle bounds, label them as the lower bound of ||O_h V_0||/RMS||O_h z||, give the upper bound as well, and drop the statement that they show V_0 being suppressed.

### exporter-and-attention 9: ffn_net_exporter.py:963 (should fix)

On Windows the SHA-256 values and byte counts in the manifest for .aim and .multi.aim do not match the files on disk. write_text converts LF to CRLF, but the hash is taken from the LF text. ffn_v2_exporter.py (lines 633 and 740) has the same line-ending change, so its reported *_aim_bytes are also wrong there.

Evidence: On Windows, for every exported bundle (14 of 14), sha256(file bytes) != manifest['sha256'][file] for both .aim and .multi.aim, and the files contain CRLF.

Second reviewer: Confirmed on Windows: for all 14 bundles the on-disk SHA-256 of .aim and .multi.aim differs from manifest['sha256']; in v2 multi_aim_bytes was 672 and the file had 697 bytes. Linux is not affected, and the .safetensors and .aimdata hashes are correct because they use write_bytes. A hash manifest that is always wrong on one platform should be fixed.

Fix: Write the encoded bytes with write_bytes, or use write_text(..., newline="\n"). Add a test that hashes the files on disk.

### exporter-and-attention 10: ffn_net_exporter.py:950 (minor)

Both exporters overwrite existing files without warning and write the data before checking that the program is valid. A failed export therefore leaves an orphan weights file or destroys an earlier good bundle with the same name.

Evidence: Files named moja.* with the content 'USER' were all replaced with no message: .aim, .safetensors, .multi.aim and .manifest.json by the first exporter, .aimdata, .multi.aim and .multi.onnx by v2. piecewise_2way with seq_len=4 raises ValueError but leaves piecewise_2way_F32_4.safetensors. In v2, a re-export with a wrongly shaped v_lo raised an error and the earlier good.aimdata was already replaced.

Second reviewer: Confirmed: piecewise_2way with seq_len=4 raises ValueError but leaves piecewise_2way_F32_4.safetensors, and a v2 re-export with a wrong v_lo raised after good.aimdata had already been replaced (hash changed). Plain overwriting of a caller-chosen name is usual behaviour; the write before validation is the real part.

Fix: Build and validate everything in memory first, then write. Refuse existing files unless overwrite=True is given.

### exporter-and-attention 11: ffn_net_exporter.py:477 (minor)

Vectors and matrices with NaN, or with values outside the float32 range, are exported without an error. Only scalars (tau, c, c_hi) are checked. The v2 exporter behaves the same way.

Evidence: A constant rule with mu[0]=NaN gives NaN in the exported f_mu and in the ONNX Runtime output. mu[0]=1e39 becomes inf in both, with only a NumPy RuntimeWarning. This happens in export_hybrid_bundle and in compile_and_export_multi.

Second reviewer: Confirmed: mu[0]=NaN and mu[1]=1e39 export without an exception in both exporters, and ONNX Runtime returns nan and inf for v2 (only a NumPy overflow warning). Scalars are checked for finiteness, vectors are not. It needs bad input.

Fix: After the cast to the storage type, require np.isfinite for all weights and rule vectors, otherwise raise ValueError.

### exporter-and-attention 12: PROJEKT.md:25 (minor)

The byte table gives threshold_rank1 (piecewise_2way) as 7d + 4 B, 8,068 B, k_min = 3. The exporter stores 5 vectors and 2 scalars and its own budget function gives a different result.

Evidence: v2_rule_byte_budget(576, 1536, {'family': 'threshold_rank1'}) returns payload 5768 B, total 6024 B, k_min 2. The exported tensors are f_u, f_mu_lo, f_mu_hi, f_w_hi and f_v_hi, which is 5d.

Second reviewer: Confirmed: v2_rule_byte_budget(576,1536,threshold_rank1) gives payload 5768, total 6024, k_min 2, and the exporter stores 5 vectors and 2 scalars. The printed 7d+4 B equals (3+4r)d+4 for r=1, so the row describes a two-sided rank-1 rule (piecewise_rank2 form with rank 1), not piecewise_2way as labelled. Documentation error that overstates the cost.

Fix: Correct the row to 5d + 8 B, 5,768 B, 6,024 B, k_min 2, or explain which other variant has 7d.

### exporter-and-attention 13: RAPORT.md:44 (minor)

The net BF16 savings in the L23 table do not use one accounting for the same rule family. This is arithmetic on the printed numbers, at 3,456 B per neuron.

Evidence: piecewise_rank2 at k=4: 13,824 - 892 = 12,932 B, which equals the PROJEKT.md cost with 256 B overhead. At k=32: 110,592 - 96,220 = 14,372 B, which is 1,440 B more for the same rule. piecewise_4way_2gate costs 19,144 B in the table, but 16,392 B in PROJEKT.md.

Second reviewer: Arithmetic confirmed: piecewise_rank2 costs 12,932 B at k=4 (the 256 B overhead) but 14,372 B at k=32; piecewise_4way_2gate costs 19,144 B at k=4, 8 and 16 against 16,392 B in PROJEKT.md. So one column mixes two overhead methods without saying so. The sign of every result stays the same.

Fix: State which overhead each number includes, or recompute all rows with one method.

### exporter-and-attention 15: ffn_attn_bridge.py:128 (minor)

The reader of GLOWICE.csv ignores the head name and assumes the rows are in the order L0.H0 to L29.H8. It checks only that there are 270 rows, so a sorted or reordered file silently assigns reads to the wrong heads.

Evidence: With a synthetic CSV where only L18.H6 has 'first' as its strongest read, the result is index 168 (correct) in normal order and index 101 (L11.H2) after the rows are reversed. There is no error.

Second reviewer: Confirmed: the same synthetic CSV gives 'first' at index 168 in normal order and 101 after reversing the rows, with no error. _parse_strongest_b_component reads only regula_B and checks only the count of 270. The docstring states the assumed order, and the file is an optional external archive, so this is a missing check, not a shown wrong result.

Fix: Read the head column and index by it, or check that it matches the expected order.

### exporter-and-attention 16: attn_proportions.py:1611 (minor)

compute_group_diagnostic accepts attention with mass on future tokens. That mass is left out of the residual, so classify_head reports a perfect fit.

Evidence: A head with all its attention on position 79 for queries 64 to 79 (a future token for 15 of 16 queries) is classified as CLASS_I with rel_l2_0 = 0.0.

Second reviewer: Confirmed: attention entirely on position 79 for queries 64-79 (future for 15 of 16) gives CLASS_I with rel_l2_0 = 0.0 and all queries Q_I. exact_dynamic_12read_error checks only the shape and sums residuals only over causal positions, while the energy uses the whole row. It needs invalid non-causal input, which a causal model does not produce.

Fix: In exact_dynamic_12read_error and compute_group_diagnostic, reject nonzero entries outside geom.causal, and also non-finite values.

## report

### report 0: PROJEKT.md:3 (should fix)

The folder calls itself a self-contained, reproducible research package, but nothing behind the SmolLM2 results in RAPORT.md is included. There are no scripts for the three cloud runs, no raw results, no text list, no group indices except L23 k=4, and no pre-registration of H1-H3.

Evidence: PROJEKT.md:3 says 'samowystarczalny, reprodukowalny pakiet badawczy i testowy'. The folder holds only 7 modules, 6 test files and 2 .md files, with no .json, .csv or .gz. A search of all *.py finds no 'PASS_ISO', 'Rule M', 'm_bar', 'strict87', 'silu_bn' or 'from_pretrained'. ffn_controls.py:3 works on 'synthetic 3-layer' mini-transformers. ffn_attn_bridge.py:3-7 reads 'AG-CLOUD-FFN-PROBE-1 REPORT.json', addresses.json, result.json.gz, limits.json, contrasts.json and GLOWICE.csv, none of which is in the repo. RAPORT.md:31 still says 'wyniki zweryfikowane', and line 78 says '3/3 zarejestrowane z góry hipotezy (H1, H2, H3)' without stating the hypotheses.

Second reviewer: Confirmed. PROJEKT.md:3 says 'samowystarczalny, reprodukowalny pakiet badawczy'. The folder holds only 7 modules, 6 tests and 2 .md files. No module loads SmolLM2 or contains the three probes (no from_pretrained, PASS_ISO, Rule M, m_bar). There are no raw results. H1-H3 are called 'zarejestrowane z góry' in RAPORT.md:78 but never stated. The only group indices given are L23 k=4 (line 14). The sibling folder research/ram-kompilacja does ship its raw data. I lowered it from blocker: PROJEKT.md:3 says 'bez wag prawdziwych modeli LLM', PROJEKT.md:35 says tests that need external archives are skipped, and the product imports nothing from here. An honest sentence in both documents is enough, though it is best added before the merge.

Fix: Add the three probe scripts, their raw result files with SHA-256, the text list and the group indices. Otherwise change PROJEKT.md:3 and the top of RAPORT.md to say that only the synthetic tests and byte formulas are reproducible, and that all SmolLM2 numbers come from private runs not included here. State H1-H3 or drop 'zarejestrowane z góry'.

### report 1: RAPORT.md:87 (minor)

The PR text says '97 heads L12..L29 replaced by one constant vector KL 0.00014'. That is not what was measured. In C4 only the pos0 part of each head (m = O_h V_0) was fixed to a per-head mean. The true attention weight g(q) and the true remainder r(q) of every head were kept.

Evidence: RAPORT.md:78 defines o(q) = g(q)·m + (1-g(q))·r(q). Line 87 reads 'C4_all97_calib_mbar (wszystkie 97 głowic naraz)'. Line 101 reads 'Rule M używa prawdziwych g i r — dowodzi niezmienniczości wektora m = O_h V_0 ..., nie pełnego zamkniętego wzoru na wyjście głowicy bez r'. Only C6 replaces whole head outputs, and only for 3 heads at q>=1.

Second reviewer: The technical reading is right. RAPORT.md:78, 87, 96 and 101 show that C4 fixes only m = O_h V_0 and keeps the true g and r; only C6 overwrites head outputs, for 3 heads at q>=1. The report itself says this correctly (line 101), so no file in the PR is wrong. The fault is only in the PR description. I had no copy of that text, so the quotation must be checked against the PR before acting on it.

Fix: Reword the PR text: 'in 97 heads the position-0 value contribution O_h V_0 was fixed to one constant vector per head, with true attention weights and the rest of the head kept: KL 0.00014, top-1 99.5%'. Say that the heads are not replaced and no bytes are saved by this.

### report 2: RAPORT.md:49 (minor)

The PR text attributes ranges to 'L23 k=32 piecewise_rank2' that come from four group sizes and two rule families. At k=32 there is one recovery value and one top-1 value.

Evidence: RAPORT.md:44-47: rank-2 recovery is 0.909 (k=4), 0.906 (k=8), 0.903 (k=16) and 0.916 (k=32). So 90.3-91.6% is the range over k, and k=32 alone is 91.6% (recomputed 1-0.0124/0.1466 = 91.5-91.6%). The lower top-1 value, 94.71%, is k=16 with piecewise_4way_2gate. The k=32 value is 95.50%. k=4 gives 95.77%, which is outside the quoted 94.7-95.5% range.

Second reviewer: The numbers are right: rank-2 recovery is 0.909/0.906/0.903/0.916 for k=4/8/16/32, and k=32 alone is 91.6% (1-0.0124/0.1466 = 0.915) with top-1 95.50%. RAPORT.md:49 is correct as written, because it gives the 90.3-91.6% range for 'wszystkie cztery rozmiary'. Only the PR description would be wrong. I had no copy of that text, so check the quotation there.

Fix: PR text: 'L23 k=32 piecewise_rank2 recovers 91.6% of KL vs the mean, KL 0.147 -> 0.0124, top-1 95.50%; across k=4..32 rank-2 recovery is 90.3-91.6%'. Give top-1 ranges per rule family.

### report 3: RAPORT.md:44 (should fix)

The random-trigger control does not support a specific content trigger in L23. Random trigger directions alone recover up to 86.7-89.0%, above the 80% pass threshold, and the main rule beats the best of them by as little as 0.002. The verdict 'PASS_ISO_80' does not exist in the published code, whose rule also requires a 0.05 margin over the random-trigger mean. That mean is not reported.

Evidence: RAPORT.md:44 (k=4): main family piecewise_4way_2gate 0.890, 'rtrig20 max' 0.888. Line 47 (k=32): 0.916 vs 0.890. ffn_v2_controls.py: 'ok_trigger = (rec_s > rt_max) and (rec_s > rt_mean + trigger_margin)' with trigger_margin=0.05; otherwise the verdict is 'REJECTED_NON_SPECIFIC_TRIGGER'. At k=4 the code can return PASSED only if the random mean is below 0.840. PROJEKT.md:13 promises the three code verdicts 'bez luzowania progu'.

Second reviewer: Confirmed. RAPORT.md:44 has the main rule at 0.890 and the best random trigger at 0.888; line 47 has 0.916 against 0.890. ffn_v2_controls.py:162 also requires rec_s > rt_mean + 0.05, otherwise the verdict is REJECTED_NON_SPECIFIC_TRIGGER. The random-trigger mean is not reported, and PASS_ISO_80 exists nowhere in the code, although PROJEKT.md:12 promises the three code verdicts 'bez luzowania progu'. The table does disclose the random maximum and the 20/20 wins, so the data are not hidden. The pass label is still weaker than the documented protocol. It is not shown that the code would reject; that depends on the missing mean.

Fix: Report the mean of the 20 random triggers for each k and the verdict of evaluate_unique_outlier_controls. If the mean is within 0.05 of the rule, write REJECTED_NON_SPECIFIC_TRIGGER. In any case, state that a random direction already recovers up to 87-89% and that PASS_ISO_80 does not include the trigger margin.

### report 4: RAPORT.md:42 (should fix)

The column 'Zysk netto BF16' and the text mix three different overhead conventions without saying so. For L23 k=4 rank-2, the sign of the result depends on which one is used.

Evidence: Recomputed from 3456 B per neuron. L23 k=4 rank-2 '+892 B' implies 12,932 B added (12,676 + flat 256). L23 k=32, same family, '+96 220 B' implies 14,372 B added (12,676 + 1,696 of itemised headers: 7 tensors·128 + 14 nodes·48 + 128). With that overhead k=4 is -548 B, not +892 B. L11 k=16 '+52 992 B' and L11+L28 '+105 984 B' use no overhead at all (55,296 - 2,304), yet line 64 calls it 'zysku netto BF16'. The folder's own v2_rule_byte_budget gives 97,660, 52,736 and 105,472 B (2·52,736) for the same cases.

Second reviewer: Recomputed and confirmed. L23 k=4 rank-2 '+892 B' equals 13824-12932 (flat 256 B). k=32 '+96 220 B' implies 14,372 B added, where the 256 B convention gives 97,660. With that overhead k=4 would be -548 B. The 4-way rows imply 19,144 B added, not the 16,392 B of PROJEKT.md:27, so -5320 and +892 in one table cell use different conventions. L11 k=16 +52,992 is payload only (the code gives 52,736). The header of table 2.3 does say 'netto payload' and line 102 says 'przed narzutami', but line 64 calls +105,984 'zysku netto BF16'. The differences are small; the sign at k=4 is the part that matters.

Fix: Use one convention for the whole report, preferably v2_rule_byte_budget with 256 B, and recompute all ΔB values and the k_min table. Otherwise name the overhead in each table. Mark payload-only figures as payload in the PR text too (+52992, +105984, +217728, +438912).

### report 5: RAPORT.md:49 (should fix)

The 'net BF16 gain' is arithmetic only. The exporter for the v2 rules (rank-2, 4-way, pos0) writes only FP32, and the BF16 exporter rejects those rules. No file produced by this folder shows the claimed saving, and the report does not say so.

Evidence: I exported a random 576×1536 layer with a k=32 piecewise_rank2 rule through compile_and_export_multi. All initializers have data type 1 (FLOAT), and the .aimdata is 10,421,231 B against 5,308,416 B for the original BF16 FFN. export_hybrid_bundle(storage_dtype='BF16') raises ValueError: "Unsupported rule family 'piecewise_rank2'". In ffn_v2_exporter.py, add_w defaults to T.FLOAT and no call passes BF16.

Second reviewer: Reproduced. compile_and_export_multi on a 576x1536 layer with a k=32 piecewise_rank2 rule gives 10 initializers, all FLOAT, and an .aimdata of 10,421,231 B against 5,308,416 B for the BF16 original. export_hybrid_bundle(storage_dtype='BF16') raises ValueError "Unsupported rule family 'piecewise_rank2'". No add_w call passes BF16, and compile_and_export_if_net writes F32 too. RAPORT.md:49 calls the saving 'czystego zysku BF16' without saying it is calculated only.

Fix: State next to the byte figures that they are calculated for BF16 storage and that the current v2 export is FP32, or add BF16 storage to the v2 exporter. Also say whether the reported KL was measured with the rule rounded to BF16.

### report 6: RAPORT.md:74 (should fix)

The stated limit for L11 and L28 is false for L28. It says the drift at pos>=1 is at most 1.0e-3, but the table gives values 17-30 times larger for L28.

Evidence: Line 74: 'Zakres L11 i L28 poza pos == 0: niski dryf pos >= 1 KL <= 1,0e-3 dotyczy wyłącznie wybranej grupy k ∈ {4, 8, 16}'. In the 2.3 table, L28 k=4 has ge1 KL 1.67e-2 and k=16 has 2.99e-2 (top-1 91.37%). Only L11 stays at or below 9.99e-4. The table also has no L28 k=8 row.

Second reviewer: Confirmed by the lines. RAPORT.md:74 states 'Zakres L11 i L28 ... pos >= 1 KL <= 1,0e-3' for k in {4, 8, 16}. Lines 58-59 give L28 ge1 KL 1.67e-2 (k=4) and 2.99e-2 (k=16), which is 17-30 times more. Only L11 (3.21e-4 to 9.99e-4) fits, and there is no L28 k=8 row.

Fix: Limit the sentence to L11 and add that for L28 the pos>=1 KL is 1.67e-2 to 2.99e-2, which is almost all of its total KL. Add the L28 k=8 row or remove k=8 for L28.

### report 7: RAPORT.md:40 (should fix)

The L23 experiment was scored on a different number of positions than the L11/L28 experiment of the same run, and the report does not give the number. The percentages fit 756 positions (12 texts of 63), not the 1008 (16 texts of 63) used elsewhere.

Evidence: I searched for a position count N that reproduces every two-decimal top-1 value. For L23 (95.77, 94.97, 94.71, 95.50, 83.86, 86.24), N must be 378, 756, 1134, 1512 and so on. For the L11/L28/L29/L00 values, N is 1008 or 2016. 95.50% is impossible with N=1008, where the neighbours are 95.44 and 95.54. The heading of 2.3 says 'wszystkie 16 tekstów holdout'; section 2.2 names no text count.

Second reviewer: Recomputed. All six L23 top-1 values fit only N = 378, 756, 1134, 1512, 1890 among multiples of 63; over every N from 50 to 1099 only 378 and 756 fit. None of the six values is possible with N=1008. All eight values of table 2.3 and all stage 3 values fit N=1008. Section 2.2 gives no text or position count, so the different sample is not disclosed. This assumes top-1 is a plain fraction of positions. The reason for the smaller sample is unknown.

Fix: State the number of texts and positions behind the 2.2 table and why it differs from 2.3. If 4 texts were left out, say which and why.

### report 8: PROJEKT.md:25 (should fix)

The byte table gives the wrong size for threshold_rank1 (piecewise_2way). The code stores 5 vectors and 2 scalars, not 7 vectors and 1 scalar, so the break-even group size is 2, not 3.

Evidence: PROJEKT.md:25: '7d + 4 B | 8 068 B | 8 324 B | 3'. ffn_v2_exporter.py:407-409: 'elif fam in ("piecewise_2way", "threshold_rank1"): elems = 5 * d; scalar_bytes = 8'. Running v2_rule_byte_budget(576, 1536, piecewise_2way) gives payload 5768, total 6024, k_min 2. The 8068 / 8324 / 3 row is what the code gives for piecewise_rank2 with rank=1.

Second reviewer: Confirmed by a run. v2_rule_byte_budget(576, 1536, piecewise_2way) gives payload 5768, total 6024, k_min 2 (the code uses 5*d elements plus 8 B). The row in PROJEKT.md:25 (8068 / 8324 / 3) is what the code returns for piecewise_rank2 with rank=1. The exporter also stores five d-vectors (f_u, f_mu_lo, f_mu_hi, f_w_hi, f_v_hi) and two scalars for this family.

Fix: Change the row to '5d + 8 B | 5 768 B | 6 024 B | 2'. Alternatively, rename it to piecewise_rank2 with rank=1 and add a correct row for threshold_rank1.

### report 10: RAPORT.md:106 (minor)

The local test statement is inaccurate. It says 7 test files and lists 6, and says all pass without mentioning the 4 skipped tests. Those are the two tests behind the 30-layer bridge and the 270-head split, the address audit, and the comparison with the debugger's address cells.

Evidence: Line 106: 'Wszystkie 7 plików testowych (...)' followed by 6 names; the folder has 6 test_*.py files. My run: 66 tests, 62 passed, 4 skipped: test_30layer_bridge_reproduces_beacon_landmarks_and_correlations, test_270_head_buckets_partition_and_landmarks, test_ana3181_independent_audit and test_exact_adapter_matches_codex_address_cells.

Second reviewer: Confirmed. RAPORT.md:106 says 'Wszystkie 7 plików testowych' and lists 6; the folder has 6. My run by file: 66 tests, all OK, 4 skipped (3 in test_ffn_attn_bridge, 1 in test_attn_proportions), with the four names the finding gives. The report does not mention the skips, although PROJEKT.md:35 explains that archive tests are skipped. The PR text already states the 4 skips, so only the count and one clause in the report need a fix.

Fix: Write '6 test files, 66 tests: 62 pass, 4 skipped because the measurement archives are not in the repository', and name what stays unchecked. Use the same wording in the PR text instead of '66 tests pass with 4 skipped'.

### report 11: RAPORT.md:27 (minor)

The PR text and the report disagree on how many rule kinds reach 0 ULP, and the tests do not guard the report's claim.

Evidence: The PR text says '0 ULP for two of them'. RAPORT.md:27 names five: constant, token_table, pos0_beacon_const, pos0_beacon_affine and piecewise_rank2. My run confirms five for y_s, on a toy layer with d=16. y_total differs by up to 524 ULP. test_ffn_v2.py asserts only rel_l2 < 1e-5 and max_abs < 1e-4 for the 8 kinds; max_ulp == 0 is asserted only for the separate pos0 `if` net.

Second reviewer: The test gap is confirmed: test_ffn_v2.py asserts only rel_l2 < 1e-5 and max_abs < 1e-4 for the eight kinds, and max_ulp == 0 only for the pos0 `if` net (line 148). My trace gives 0 ULP on y_s for exactly the five kinds RAPORT.md:27 names, and y_total up to 524 ULP with max_abs 9.54e-7. The report line is therefore accurate. The mismatch is only with the PR description, which I had no copy of to check.

Fix: Use the same statement in both places: '0 ULP on the rule output y_s for five of eight kinds on a d=16 synthetic layer; total output within 9.54e-7'. Add max_ulp == 0 assertions for those five, or call it an observation.

### report 12: PROJEKT.md:15 (minor)

The documents and comments refer to files and internal messages that a public reader cannot find.

Evidence: PROJEKT.md:15 names an adapter for 'netdbg/address_cells.py', but no such file exists in the PR tree. RAPORT.md:33 cites 'stat#3171'. Code comments cite 'ana#3181', 'rev#3161', 'rev#3162' and '#3205', and test_ffn_controls.py:849 says 'codex rev#3161'. RAPORT.md also cites an 'independent QR archive' (line 13), '0/948' (line 64) and a 'team review' (line 97) with no source.

Second reviewer: Confirmed. PROJEKT.md:15 names netdbg/address_cells.py, and no such file is in the exported tree. RAPORT.md:33 cites stat#3171. The code cites ana#3181 (attn_proportions.py:3, 22, 1841, 1850), #3205 and #3206 (ffn_attn_bridge.py:328), rev#3162 (test_ffn_aim_proto.py:155) and 'codex rev#3161' (test_ffn_controls.py:849). The 'niezależne archiwum QR' (line 13), '0/948' (line 64) and the team review (line 97) have no source. PROJEKT.md:35 partly covers this by listing AIM_DEBUGGER_ROOT and the archives as external. This is a readability problem for a public reader, not a correctness one.

Fix: Remove the internal message numbers or replace them with a short description. State that netdbg and the archives are not part of this repository, and give a source or 'unpublished' for each independent confirmation.
