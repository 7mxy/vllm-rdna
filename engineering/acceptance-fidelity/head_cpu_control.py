"""Project identical recorded native corrected rows under controlled CPU modes.

BF16 output rounding is not a GPU BF16 GEMM reproduction. It only tests whether
the ranking is sensitive to projection-output precision on identical inputs.
"""
import json
from pathlib import Path
import autoregressive_scorer as reference
import torch
import torch.nn.functional as F
from safetensors import safe_open
from controlled_replay import SAMPLES, load_capture, prefix


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    with safe_open(str(Path(reference.TARGET)/'kp-dense.safetensors'),'pt') as weights:
        head = weights.get_tensor('head.weight').float()
    reports = []
    for name in SAMPLES:
        sample,target,meta = load_capture(name)
        ids32, idsround, rows = [], [], []
        for slot in range(1,6):
            hidden = sample['activations']['hidden_correction'][slot-1]['output'][:,slot].float()
            logits = F.linear(hidden,head)
            rounded = logits.bfloat16().float()
            ids32.append(int(logits.argmax(-1)[0]))
            idsround.append(int(rounded.argmax(-1)[0]))
            values, indices = logits.topk(10,-1)
            rows.append(dict(slot=slot,fp32_ids=indices[0].tolist(),fp32_values=values[0].tolist(),
                bf16_rounded_values=values[0].bfloat16().float().tolist(),
                fp32_token=ids32[-1],bf16_output_rounded_token=idsround[-1],
                recorded_native_token=int(sample['proposals'][0,slot-1])))
        reports.append(dict(sample=name,anchor=meta['anchor'],target=target,rows=rows,
            fp32_tokens=ids32,bf16_output_rounded_tokens=idsround,
            fp32_prefix=prefix(ids32,target),bf16_output_rounded_prefix=prefix(idsround,target),
            native_prefix=prefix(sample['proposals'][0].tolist(),target),
            limitation='Native logits absent. Recorded later slots have native feedback; this is not a self-fed reference rollout.'))
    Path('head-cpu-control.json').write_text(json.dumps(reports,indent=2))
    print(json.dumps([{k:v for k,v in x.items() if k != 'rows'} for x in reports],indent=2))
    reference.assert_no_kfd()


if __name__ == '__main__':
    main()
