# Annotation Guide — Karachi Local Vehicles

Use the same definitions across annotators and sources.
This guide fixes the class boundaries, the box rules and the QA protocol.

---

## 1. Class definitions

### `rickshaw` — passenger three-wheeler
- Three wheels, a passenger cabin behind the driver, usually yellow/black, green, or decorated.
- Includes: classic auto-rickshaw, CNG rickshaw, shared rickshaw.
- **Excludes:** pedal cycle-rickshaws (do not annotate), motorcycles with side-loads.
- Box the whole vehicle, including the roof canopy and rear bumper.

### `bus` — bus / coach / minibus
- Any large passenger vehicle: city bus, intercity coach, Hiace-style minibus.
- **Excludes:** vans used for goods, school vans with <10 seats (use your judgement: if it looks like a minibus, label `bus`).
- Box the whole body, not just the visible windows.

### `motorcycle` — two-wheeler
- Motorcycle, scooter, delivery bike.
- Box the **vehicle**, including the rider if the rider is on it, because the rider is part of the silhouette.
- **Excludes:** bicycles (do not annotate), rickshaws.

---

## 2. Box rules

1. **Tight but complete.** The box should touch the vehicle's visible extremities: tyres, mirrors, canopy, rear bumper.
2. **Occluded objects:** box the **estimated full extent**, not only the visible pixels — if ≥ 20% is visible *and* you can identify the class.
3. **Skip** an object if:
   - less than ~20% is visible,
   - it is smaller than 16×16 px,
   - it is so blurred that the class is a guess,
   - it is a reflection or on a billboard/screen.
4. **Truncated at the image edge:** box the visible part; do not extend beyond the image.
5. **One box per vehicle.** No nested or duplicate boxes.
6. **Do not label** people, carts, animals, traffic signs, or regular cars (cars are not in the ontology).
7. If two vehicles overlap heavily, still give each its own box; overlap is fine.

---

## 3. Ambiguous cases (decide once, apply everywhere)

| Situation | Decision |
|---|---|
| Rickshaw carrying goods on the roof | `rickshaw` (the vehicle is a passenger rickshaw) |
| Minibus / Hiace | `bus` |
| Ambulance / police van | `bus` only if bus-sized; otherwise skip |
| Motorcycle with 3 riders | `motorcycle`, one box |
| Vehicle in a mirror or on a poster | skip |
| Vehicle at night with only lights visible | skip (class not identifiable) |

When in doubt, ask the other annotator **before** drawing, and add the case to this table.

---

## 4. Order of work

1. Annotate in batches of ~100 images, sorted by scene so context is consistent.
2. Start with daytime, uncrowded images; finish with night and rush hour.
3. Do not switch classes mid-batch.
4. Every 100 images, review 10 at random with the other annotator.

---

## 5. Quality control

### Double-annotation set (10%)
- Every annotator labels the same 10% of images **independently**.
- Compute per-image agreement:
  - matched boxes at IoU ≥ 0.70,
  - class agreement on matched boxes.
- Target: **≥ 90% class agreement, ≥ 0.70 mean IoU** on matched boxes.
- Discuss every disagreement; update this guide if a rule was missing.

### Weekly audit
- Random 20 images: count missed vehicles and wrong classes.
- Track the miss rate; if > 10%, slow down and re-read section 2.

### Common errors to check before export
- [ ] Boxes drawn on riders only, not the motorcycle
- [ ] Pedal cycle-rickshaws labelled as `rickshaw`
- [ ] Boxes around groups of vehicles instead of one each
- [ ] Empty label files for images that clearly contain vehicles
- [ ] Class ids shifted (check the export `data.yaml` order)

---

## 6. Export settings

**Roboflow**
- Project type: Object Detection
- Classes exactly: `rickshaw`, `bus`, `motorcycle`
- Export format: **YOLOv8/YOLO11** (not COCO, not VOC)
- Do **not** apply preprocessing resize/augmentation — the pipeline handles that.

**CVAT**
- Export format: **YOLO 1.1**
- Keep the `obj.names` / `classes.txt` file — the importer needs it.

Then:
```bash
python -m src.import_yolo --src path/to/export --out khi_<name> --dry-run
python -m src.import_yolo --src path/to/export --out khi_<name> \
    --origin "Own footage, <location>" --license "Authorized local footage"
python -m src.prepare_dataset --clean
```

`import_yolo` prints the mapping it inferred. If a class shows `DROP`, edit
`data/raw/<name>/source.yaml` and add it under `mapping`, e.g.

```yaml
mapping:
  three wheeler: rickshaw
  mini bus: bus
```

---

## 7. Privacy before upload

- Blur faces in the frame extractor: `--blur-faces`.
- Blur number plates in Roboflow/CVAT with the blur tool, or cover them before export.
- Do not upload frames that show identifiable people in close-up, private property interiors, or security-sensitive locations.
- Keep the original clips in private storage; never commit them to git.

