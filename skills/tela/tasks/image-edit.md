# Image Editing Playbook (`--ref`, `--snapback`, `--from`)

Task-based guide for editing existing images in `tela` — choosing the right model, deciding `--snapback on` vs `--snapback off`, transferring outfits onto scenes or character turnaround sheets, chaining multi-turn edits without drift, running on tight VRAM, and remixing any render 1:1 with `--from`.

---

## 1. Choosing the right model

| Use case | Pick | Why |
|---|---|---|
| **Prompt-driven zero-mask edits** (swap a prop, pet, expression, hairstyle, or garment without drawing a mask) | **Ideogram 4.6 dev** (`ideogram_4.6_int8_convrot.safetensors`) | Follows natural-English edit instructions in 12 steps (`4.05 s` DiT on RTX 4090); `--snapback on` locks untouched pixels bit-exact to `ref[0]`. |
| **Multi-ref wardrobe & character-sheet transfers** (apply an outfit reference onto a portrait or 3-panel turnaround sheet) | **Ideogram 4.6 dev** | Native 2–3 `--ref` spatial conditioning (`4.44 s` portrait / `5.98 s` `1920×960` sheet on RTX 4090) preserves face identity and front/back geometry cleanly. |
| **Chained multi-turn edits** (`e01 -> e02 -> e03`) | **Ideogram 4.6 dev** | `--snapback on` prevents cumulative VAE blur/color drift across untouched regions over repeated passes. |
| **Global scene & lighting relights** (sunny plaza → neon rain night, studio → outdoor) | **Ideogram 4.6 dev** (`--snapback off`) | Keeps subject identity/pose from `--ref` while freely repainting lighting, atmosphere, and background across the full canvas. |
| **Signage, poster & typography edits** | **Ideogram 4.6 dev** | Crisp quoted display text & native 1K–2K typography (`2.20 s` 1K / `11.98 s` 2K DiT). |
| **Strict pixel-mask-bounded inpainting** (`--canvas` + `--mask`, `--denoise`, `--diff-diffusion`, `--facefix`) | **Ideogram 4.6 dev** (`1.02 s` DiT on RTX 4090) or **MiniMax-H3 `i2i`** (`16.82 MP`) | Both share `tela`'s model-agnostic inpaint & DiffDiffusion engine; pick Ideogram 4.6 for fast 1K–2K masked edits & `/v1/images/edits`, or MiniMax-H3 `i2i` ([`tasks/minimax-h3/i2i.md`](minimax-h3/i2i.md)) for native 16.82 MP stills & video inpainting. |

Read [`../models/ideogram-4.6.md`](../models/ideogram-4.6.md) for Ideogram 4.6 weight download, geometry limits, LoRA loading, and benchmarks, or [`minimax-h3/i2i.md`](minimax-h3/i2i.md) for MiniMax-H3 masked inpainting.

---

## 2. Plain-English `--snapback` guide (Ideogram 4.6)

`--snapback` controls whether `tela` locks untouched pixels back to your input `--ref` after VAE decode (using a 60 px CIE Lab-matched feathered seam around edited regions so lighting matches seamlessly with zero halos):

- **`--snapback on` (default when output size matches `ref[0]`):** Use for **local edits** — prop/drink swaps, pet swaps, facial expression changes, wardrobe swaps inside the same scene, character-sheet outfit swaps where the studio backdrop/portrait panel should stay locked, and chained multi-turn edits.
  - **Rule:** Omit `--size` (or pass `ref[0]`'s exact `WxH`) so output dimensions match `ref[0]`. (`--preset ideogram4.6` only sets `steps=12`, `sampler=euler`, `quant=dit=int8`, `quant=text=int8` and does not override `--size`.)
  - **Prompt tip:** Explicitly name what stays untouched (`"Keep her face, hair, hand, espresso cup, and sunny Milanese cafe completely unchanged."`) so the edit diff stays tightly localized.
- **`--snapback off`:** Use for **global changes** — full background swaps, day-to-night relights, weather/atmosphere shifts, style transfers, or 2–3 ref scene fusions where `ref[0]`'s original background must NOT be pasted back onto the new image.

---

## 3. Copy-paste CLI recipes

All recipes below default to full-fidelity INT8 (`--quant dit=int8 --quant text=int8`) and omit `--size` whenever `--snapback on` should match `ref[0]` automatically.

### Recipe 1 — Single-ref prop, pet, expression, or wardrobe swap (`--snapback on`)

```bash
# Prop / drink swap (4.05 s DiT on RTX 4090)
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --ref portrait.png --snapback on --steps 12 --seed 42 \
  --prompt "Replace the white espresso cup and saucer in her hand with a chilled glass of bright orange Aperol Spritz with ice cubes and a fresh orange slice. Keep the woman, her face, dress, white ermine, marble table, and sunny Milanese cafe completely unchanged." \
  -o edit_aperol.png

# Expression change (4.05 s DiT on RTX 4090)
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --ref portrait.png --snapback on --steps 12 --seed 42 \
  --prompt "Change her serious expression into a warm, joyful candid laugh with her mouth open mid-laugh, natural teeth showing, and eyes happily crinkled. Keep her identity, hair, dress, espresso cup, and cafe background completely unchanged." \
  -o edit_laugh.png

# Pet / foreground object swap
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --ref portrait.png --snapback on --steps 12 --seed 42 \
  --prompt "Replace the white ermine on the marble table with a tiny photorealistic emerald-green and gold baby dragon with folded wings sitting calmly next to the saucer. Keep the woman, her face, dress, and cafe completely unchanged." \
  -o edit_dragon.png
```

### Recipe 2 — Global scene & lighting relight (`--snapback off`)

Pass `--snapback off` (and `--size` matching the framing you want) so the model freely repaints lighting, reflections, and background across the whole canvas:

```bash
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --ref portrait.png --snapback off --size 1024x1408 --steps 12 --seed 42 \
  --prompt "Keep the exact same woman in her crimson Renaissance dress, black bead necklace, forehead band, holding the white espresso cup with the white ermine on the marble table in the exact same pose and framing, but transform the sunny afternoon plaza behind her into a rain-soaked neon cyberpunk Milan night with glowing magenta and cyan Italian neon signs reflecting on wet cobblestones, casting subtle cyan and magenta neon rim light across her face, dress, and the white ermine." \
  -o edit_cyberpunk_night.png
```

### Recipe 3 — 2-Ref outfit transfer onto a scene or character turnaround sheet

Always pass the **subject / character sheet first** (`--ref 1` = `"the first image"`) and the **outfit reference second** (`--ref 2` = `"the second image"`). Name every garment explicitly (top, bottom, footwear, accessories) and, on turnaround sheets, explicitly specify strict **front** and **back** views so the back panel does not twist toward the camera:

```bash
# 3A. 2-Ref outfit transfer onto a scene portrait (4.44 s DiT on RTX 4090; --snapback on locks face & cafe)
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --ref cafe_portrait.png --ref outfit.jpg \
  --snapback on --steps 12 --seed 42 \
  --prompt "Replace the crimson Renaissance dress on the woman in the first image with the fitted low-cut black scoop-neck tank top and matte black leather mini skirt from the second image. Keep her exact face, pale skin, hairstyle with black forehead band, black bead necklace, hand holding the espresso cup, white ermine, marble table, and sunny Milanese cafe completely unchanged." \
  -o cafe_outfit_swap.png

# 3B. 2-Ref wardrobe transfer onto a 3-panel character turnaround sheet (5.98 s DiT at 1920x960)
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --ref character_sheet_1920x960.png --ref outfit.jpg \
  --size 1920x960 --snapback on --steps 12 --seed 101 \
  --prompt "Update the 3-panel character turnaround sheet of the woman from the first image so she wears the exact outfit from the second image: a fitted low-cut black scoop-neck tank top, matte black leather mini skirt, and pointed-toe woven black mules. Left panel: strict full-body front view standing straight facing forward. Center panel: strict full-body back view seen directly from behind showing the deep-scoop back of the black tank top, the back of the black leather mini skirt, and the heels of the black mules. Right panel: close-up front portrait preserving her exact face, pale skin, dark hair with black forehead band, and black beaded necklace. Keep the clean neutral studio sheet layout and lighting identical to the first image." \
  -o sheet_outfit_swap.png
```

### Recipe 4 — Chained multi-turn edits (`e01 -> e02 -> e03`)

With `--snapback on`, feed each turn's output as the next turn's `--ref`. Untouched background pixels stay pixel-exact through every pass:

```bash
# Turn 1: swap wardrobe
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors --quant dit=int8 --quant text=int8 \
  --ref portrait.png --snapback on --steps 12 --seed 101 \
  --prompt "Replace her sweater with a structured ivory silk shirt with rolled cuffs, preserving her face, hair, and background." \
  -o e01.png

# Turn 2: add eyewear onto e01.png
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors --quant dit=int8 --quant text=int8 \
  --ref e01.png --snapback on --steps 12 --seed 102 \
  --prompt "Add tortoiseshell acetate sunglasses resting naturally on her nose bridge, keeping her ivory silk shirt, hair, and background intact." \
  -o e02.png

# Turn 3: edit prop & background signage onto e02.png
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors --quant dit=int8 --quant text=int8 \
  --ref e02.png --snapback on --steps 12 --seed 103 \
  --prompt 'Place a ceramic espresso cup on the marble table in front of her and change the cafe window lettering to read "BAR BRERA".' \
  -o e03.png
```

### Recipe 5 — Low-VRAM editing (`--vram-budget 8gb` / `3gb`)

`Ideogram4Dit` streams blocks cleanly down to **`3 GB` VRAM + `8 GB` RAM** (`2.64 GiB` peak on `--ref` edits) with bit-exact parity (`0.0` MAE / `∞ dB` PSNR vs 24 GB resident):

```bash
# 8 GB GPU (RTX 3060 Ti / 3070 / 4060 / 4070 laptop)
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --vram-budget 8gb \
  --ref portrait.png --snapback on --steps 12 --seed 42 \
  --prompt "Replace the coffee mug on the table with a matte black stoneware cup." \
  -o edit_8gb.png

# 3 GB VRAM + 8 GB RAM extreme budget (add --spill-dir on NVMe if host RAM is also tight)
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --vram-budget 3gb --ram-budget 8gb \
  --ref portrait.png --snapback on --steps 12 --seed 42 \
  --prompt "Replace the coffee mug on the table with a matte black stoneware cup." \
  -o edit_3gb.png
```

### Recipe 6 — Re-running, remixing, and stripping metadata (`--from` & `--metadata`)

By default (`--metadata embed`), `tela render` embeds the full replayable `RenderSpec` JSON inside the PNG `tEXt` chunk (`tela`). Use `--from` to recreate 1:1 or override any flag on top of an earlier edit without retyping the full command, and `--metadata none` when exporting clean files for social upload:

```bash
# Exact 1:1 replay of an earlier edit (never overwrites the source unless -o points to it)
tela render --from edit_aperol.png -o replay.png

# Remix: try a new seed, switch --snapback, or tweak the prompt directly from edit_aperol.png
tela render --from edit_aperol.png --seed 99 -o edit_aperol_s99.png
tela render --from edit_aperol.png --snapback off --prompt "Same scene at golden dusk with warm cafe string lights." -o edit_dusk.png

# Write a JSON sidecar alongside the image (out.json), or strip metadata cleanly for social uploads
tela render --from edit_aperol.png --metadata sidecar -o archive_edit.png
tela render --from edit_aperol.png --metadata none -o clean_upload.png
```
