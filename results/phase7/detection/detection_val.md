# Detection on GTSDB val photos

Colour-and-shape proposals, HOG + linear SVM verifier, small CNN classifier. A detection counts when IoU >= 0.5 with a true sign of its category.

| | signs | detections | AP | best F1 | recall at end |
|---|---|---|---|---|---|
| any sign | 172 | 8453 | 0.626 | 0.677 | 0.709 |
| prohibitory | 83 | 904 | 0.738 | 0.803 | 0.759 |
| danger | 33 | 2714 | 0.597 | 0.677 | 0.697 |
| mandatory | 20 | 885 | 0.729 | 0.737 | 0.950 |
| other | 36 | 3950 | 0.334 | 0.415 | 0.472 |

## Where signs are lost (verifier cut +0.851, best F1 on validation)

| stage | signs | share |
|---|---|---|
| true signs | 172 | 100.0% |
| proposed | 123 | 71.5% |
| kept by the verifier | 109 | 63.4% |
| named right | 108 | 62.8% |
