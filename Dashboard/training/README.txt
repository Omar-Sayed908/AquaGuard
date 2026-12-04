Put the Ultralytics training run of the CURRENT model here (the run folder that holds results.csv, plots and the weights/ subfolder):

  results.csv, results.png
  confusion_matrix.png, confusion_matrix_normalized.png
  PR_curve.png, P_curve.png, R_curve.png, F1_curve.png
  labels.jpg, labels_correlogram.jpg
  train_batch0.jpg ..., val_batch0_labels.jpg, val_batch0_pred.jpg

Subfolders are fine. The dashboard finds the files automatically and shows them on the
"Model training" and "Data and EDA" pages. Nothing else needs to change.

Keep only files from the model that is in weights/. Plots from an earlier model would be shown next to the new model's numbers.
