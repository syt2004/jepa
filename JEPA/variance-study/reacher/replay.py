"""Re-render both candidate plans in preregistered representative queries."""
import numpy as np
from PIL import Image
from simulate import HERE, wrapper
import sys
sys.path.insert(0,str(HERE.parent))
from analyze import analyze

def main():
    cache = np.load(HERE/"endpoints.npz")
    states = np.load(HERE/"states.npz")
    rows,summary = analyze("reacher","alias",cache["z"],cache["goal"],cache["pred"])
    env=wrapper()
    for qi in set([summary["example"],summary["nonflip_example"]])-{None}:
        out = HERE/"frames"/f"q{qi:02d}"
        for k in [rows[qi]["point"], rows[qi]["challenger"]]:
            for r,v in enumerate(states["velocities"][qi,1:]):
                env.reset(seed=911+qi)
                env.set_state(states["pose"][qi],v)
                for t in range(26):
                    if t in (0,10,25):
                        px=env.render()
                        Image.fromarray(px).save(out/f"k{k}_r{r}_t{t:02d}.png")
                        if t==25:
                            np.testing.assert_array_equal(px,np.array(Image.open(out/f"k{k}_v{r+1}.png")))
                    if t<25:
                        env.step(states["actions"][qi,k,t])
        print(qi,rows[qi]["point"],rows[qi]["challenger"])
    env.close()

if __name__=="__main__":
    main()
