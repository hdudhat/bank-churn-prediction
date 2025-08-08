from sklearn.linear_model import LogisticRegression

def train_logreg(X_train, y_train):
    clf = LogisticRegression(max_iter=500)
    clf.fit(X_train, y_train)
    return clf
