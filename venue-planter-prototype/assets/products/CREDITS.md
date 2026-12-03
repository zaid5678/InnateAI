# Product reference photos: STAND-INS

The brief's three client reference photos weren't available to us, so these openly licensed photos of real
planters stand in for the client's SKUs. The pipeline treats them exactly as it would the client's photography:
cut out once, never regenerated, checked for fidelity after compositing. To use the real products, replace the
images, update `products.json` (real heights), and delete `cutouts/`.

Heights in `products.json` are assumed catalogue dimensions for the stand-ins, not measured values.

| File | Source | Author | Licence |
|---|---|---|---|
| `olive_grey_round_pot.jpg` | [Commons: 'Olea europaea' Olive at Capel Manor College Gardens](https://commons.wikimedia.org/wiki/File:%27Olea_europaea%27_Olive_at_Capel_Manor_College_Gardens_Enfield_London_England.jpg) | Acabashi | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| `olive_terracotta_pot.jpg` | [Commons: Olive tree in jar 2016d](https://commons.wikimedia.org/wiki/File:Olive_tree_in_jar_2016d.jpg) | Øyvind Holmstad | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |

The photos were downscaled to 2000 px, with no other edits, and cut out with rembg (IS-Net). Composites containing
these products are derivative works and are shared under CC BY-SA 4.0 with the attribution above.

**Rejected during catalogue prep, which is the point of doing cutout QA once per SKU:**
- "Olivier Luxembourg" (Versailles box, CC0): the matting model dropped the olive canopy, so the cutout wasn't the product.
- "Plectranthus in a ceramic pot" (CC0): a clean cutout, but it's an indoor tabletop plant, and the vision judge correctly
  refused to accept it as a street planter.

Only two SKUs are included for that reason.
