import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

def evaluate_preds(y_true_onehot, y_pred_probs, class_names):
    y_true = np.argmax(y_true_onehot, axis=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    cm = confusion_matrix(y_true, y_pred)
    return report, cm
