import numpy as np
from braindecode.visualization import plot_confusion_matrix
from sklearn.metrics import confusion_matrix


def plot_confusion(y_true, y_pred, class_names):
    """Confusion matrix of encoded labels. braindecode draws predictions on the y-axis and
    targets on the x-axis (the transpose of sklearn's layout)."""
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    return plot_confusion_matrix(
        cm,
        class_names=class_names,
        figsize=(11, 11),
        rotate_row_labels=0,
        rotate_col_labels=45,
        class_names_fontsize=9,
    )
