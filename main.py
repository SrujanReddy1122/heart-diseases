import numpy as np
import pandas as pd
import sys
import sklearn
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import r2_score,accuracy_score,classification_report
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")
import pickle

class KNN_ALGORITHM:
    def __init__ (self , path):
        try:
            self.path = path
            self.df = pd.read_csv(self.path)
            self.x =self.df.iloc[ : ,  :-1]
            self.y = self.df.iloc[ : , -1 : ]
            self.x_train , self.x_test , self.y_train , self.y_test = train_test_split(self.x,self.y, test_size= 0.2, random_state=42)
        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f"error is from :{er_lineno.tb_lineno} : due to :{er_type} : reason :{er_msg} ")

    def training(self):
        try:
            self.reg = KNeighborsClassifier()
            self.reg.fit(self.x_train, self.y_train)
            predict_value = self.reg.predict(self.x_train)
            print(f"confusion matrix : \n : {confusion_matrix(self.y_train, predict_value)}")
            print(f"Accuracy score : \n : {accuracy_score(self.y_train, predict_value)}")
            print(f"classification report: \n : {classification_report(self.y_train, predict_value)}")



        except Exception as e:
            er_type,er_msg,er_lineno = sys.exc_info()
            print(f"error is from :{er_lineno.tb_lineno} : due to :{er_type} : reason :{er_msg} ")



    def testing(self):
        try:
            predicted = self.reg.predict(self.x_test)
            print(f"Test accuracy score : \n : {accuracy_score(self.y_test , predicted)}")
            print(f"Test confusion matrix : \n : {confusion_matrix(self.y_test , predicted)}")
            print(f"classification report : \n : {classification_report(self.y_test , predicted)}")
        except Exception as e:
            er_type,er_msg,er_lineno = sys.exc_info()
            print(f"error is from :{er_lineno.tb_lineno} : due to :{er_type} : reason :{er_msg} ")

    def save_model(self):
        try:
            with open("KNN_Heart_model.pkl", "wb") as f:
                pickle.dump(self.reg , f)
            with open ("KNN_Heart_model.pkl", "rb") as r:
                model = pickle.load(r)
        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f"error is from :{er_lineno.tb_lineno} : due to :{er_type} : reason :{er_msg} ")


if __name__ =='__main__':
    try:
        dataset_path = "C:\\Users\\nimma\\OneDrive\\Desktop\\srujan reddy\\vihara tech\\Heart\\heart.csv"
        anil = KNN_ALGORITHM(dataset_path)
        anil.training()
        anil.testing()
        anil.save_model()
    except Exception as e:
        er_type, er_msg, er_lineno = sys.exc_info()
        print(f"error is from :{er_lineno.tb_lineno} : due to :{er_type} : reason :{er_msg} ")
