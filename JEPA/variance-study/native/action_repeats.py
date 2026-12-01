"""Test exact 25-step control reuse without requiring equal numeric poses."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
t = np.load(here.parent/'pusht/expert.npz')
a, o, l = (t[k] for k in ('action','ep_offset','ep_len'))
i = np.concatenate([np.arange(b,b+n-25) for b,n in zip(o,l) if n>25])
k = np.ascontiguousarray(a[i]).view('V8').ravel()
_,inv,n = np.unique(k,return_inverse=True,return_counts=True)
candidates=i[n[inv]>1]
groups=defaultdict(list)
for start in candidates:
    groups[a[start:start+25].tobytes()].append(int(start))
repeats=[v for v in groups.values() if len(v)>1]
episodes=[np.unique(np.searchsorted(o,v,side='right')-1) for v in repeats]
result = dict(eligible=len(i),repeated_first_action_windows=len(candidates),
              repeated_plan_windows=sum(map(len,repeats)),repeated_plans=len(repeats),
              repeated_plans_across_episodes=sum(int(len(e)>1) for e in episodes))
(here/'pusht_action_repeats.json').write_text(json.dumps(result,indent=2))
print(result)
