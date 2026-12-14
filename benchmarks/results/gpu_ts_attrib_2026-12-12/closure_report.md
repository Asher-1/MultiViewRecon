# Closure run 2026-12-13 00:15:35

## idle gate
- waited: 360s of a 600s grace, threshold co-tenant SM% <= 5
- quiet GPU found: **yes**
- idle mode file: none
- last poll: IDLE   intervals=10 sm_med=0.0 sm_min=0.0 sm_max=0.0 top=Xorg(G)=0,gnome-shell(G)=0,chrome --type=g(G)=0,QoderCN --gpu-p(G)=0,radium --crashp(G)=0,Qoder --gpu-pre(G)=0 compute_apps=0

## T1 idle-gated moge2/moge3 attribution
- ran: yes, see report_idle.txt / report_idle_mode_split.txt
- arms: 40 rows, 36 valid (clock+co-tenant gated), 0 skipped for no quiet GPU

## C1 patch stack
- verify_ggml_patch_stack.sh rc=0 — RESULT: PASS

## C2 pi4 reference determinism
```
det_a vs det_b (SAME env): tensors 121/121, common 121, md5 differ 15
    local_points: 0c9f2a22b5 vs 76b5778e9d
    points: 2450109306 vs 409756eca1
    ref_f0_iter0_logdepth: 4570493836 vs 6999468035
    ref_f0_iter0_residual: 5335eea15d vs 509b9b0787
    ref_f0_iter1_logdepth: d44f5d24b2 vs 76d566e932
    ref_f0_iter1_residual: 70b9e038b9 vs 7213e8f02a
    ref_f0_iter2_logdepth: fbeacf896a vs dfd1b58873
    ref_f0_iter2_residual: 24323daf3c vs e1d74642c2
det_a vs moge-cuda-env ref: tensors 121/121, common 121, md5 differ 108
    conf: e77ad7ced6 vs 7b81e66f31
    dec_step0_frame: 851aa85db0 vs 7edbc7aea4
    dec_step0_global: 51f15d22a2 vs 18b7c9a87b
    dynamic_mask: 47be08fc3d vs 5fc3ac3b47
    enc_blk0: 890e66a6d3 vs 2e6ad317d1
    enc_blk11: f54df45d6d vs 8ccc39f9b2
    enc_blk17: 8ae3c5a148 vs dbe4f13c29
    enc_out: 9f37b9e164 vs a308d0fa67
det_a vs pre-wipe kept manifest: tensors 121/121, common 121, md5 differ 108
    conf: e77ad7ced6 vs beee09a1b5
    dec_step0_frame: 851aa85db0 vs 371a7f36af
    dec_step0_global: 51f15d22a2 vs a094e48bad
    dynamic_mask: 47be08fc3d vs f45d27b0b4
    enc_blk0: 890e66a6d3 vs 34633e4352
    enc_blk11: f54df45d6d vs fe47ab109a
    enc_blk17: 8ae3c5a148 vs 40eb97ba45
    enc_out: 9f37b9e164 vs f75ea576d2
```

## C3 gates / contract
- fleet: MATRIX: 69/69 PASS, 0 FAIL
- pi4 f16act: MATRIX: 4/4 PASS, 0 FAIL
- test_capi cpu: log present
- test_capi cuda: log present
- test_capi vulkan: log present
