from pipeline import mlp
from data import Data
from sklearn.metrics import accuracy_score , classification_report

loader=Data(random_state=42,train_size=0.8)
x_train,x_test,y_trian, y_test=loader.train_test()
pipe=mlp()
pipe.preprocessing(x_train,y_trian)
y_pred=pipe.predict(x_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))