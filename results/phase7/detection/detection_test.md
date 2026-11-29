# Detection on GTSDB test photos

Colour-and-shape proposals, HOG + linear SVM verifier, small CNN classifier. A detection counts when IoU >= 0.5 with a true sign of its category.

| | signs | detections | AP | best F1 | recall at end |
|---|---|---|---|---|---|
| any sign | 361 | 23782 | 0.614 | 0.691 | 0.681 |
| prohibitory | 161 | 3237 | 0.746 | 0.816 | 0.764 |
| danger | 63 | 6247 | 0.700 | 0.735 | 0.809 |
| mandatory | 49 | 3293 | 0.579 | 0.626 | 0.755 |
| other | 88 | 11005 | 0.315 | 0.437 | 0.386 |

## Where signs are lost (verifier cut +0.851, best F1 on validation)

| stage | signs | share |
|---|---|---|
| true signs | 361 | 100.0% |
| proposed | 248 | 68.7% |
| kept by the verifier | 218 | 60.4% |
| named right | 214 | 59.3% |
