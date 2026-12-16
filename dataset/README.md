Images are not tracked by git. Place the palmprint images under `dataset/PalmPrint/` and
`dataset/PalmRepaly/` (see the Data Preparation section of the root README for the expected
layout), then point the CSV manifests at them.

This project reads images exclusively from CSV manifests, so no directory scanning is performed.

Training is one-class: the training CSV must contain bona fide palm images only.
Validation and test CSVs may contain bona fide, print attack and screen replay attack images.

CSV format:

```
image_path,id,attack_type,label
dataset/PalmPrint/015M/Real/015_F_L3.jpg,015M,real,0
dataset/PalmRepaly/part1/test/124/f1/75.jpg,PRepaly_124,screen_f1,1
```

- `image_path`: absolute path, or path relative to the repository root
- `id`: subject identifier, optional (defaults to the row index)
- `attack_type`: `real`, `print_bend`, `print_flatten` or `screen_f1` … `screen_f5`, optional
- `label`: `0` for bona fide, `1` for spoof
