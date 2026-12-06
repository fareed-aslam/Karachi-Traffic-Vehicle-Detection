# Demo and figure sources

The [synthetic traffic scene](synthetic-traffic.jpg) was created with OpenAI ImageGen for the public demo. It is outside the training and evaluation data.

<details>
<summary>Image generation prompt</summary>

> Generate one wide 3:2 photorealistic synthetic vehicle-detection demo input image. Street-level natural daylight on a fictional Karachi-inspired urban roadway, a yellow and black enclosed passenger auto-rickshaw in the foreground at left, a painted red/orange city bus in the middle distance, and a small black motorcycle with a helmeted rider seen from behind on the right, each vehicle well separated and fully visible. Cloth or shade obscures everyone else's face. Show no readable faces, license plate numbers, storefront text, logos or watermarks. Everyday documentary-style road scene with vehicles in good light, sharp outlines, restrained colors. Pure photo, no borders, no text, no detection overlays.

</details>

Run `python scripts/plot_readme_figures.py` from the repository root to regenerate the [per-class benchmark chart](benchmark-ap50.png) and [validation curves](validation-curves.png) from the published aggregate records.
