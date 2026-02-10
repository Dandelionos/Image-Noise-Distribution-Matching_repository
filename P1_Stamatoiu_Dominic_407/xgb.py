import pandas as pd
import numpy as np
import os
from scipy.spatial.distance import cosine
from scipy.stats import entropy
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.ndimage import gaussian_filter
from xgboost import XGBClassifier
import itertools
from sklearn.preprocessing import StandardScaler
from scipy.stats import skew, kurtosis, entropy
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import spearmanr, kendalltau


#facem dot product intre cele 2 imagini dupa ce le normalizam
def dot_product(imagine_1, imagine_2):

    #transformare intr-un vector cu o dimensiune
    o_dim_imagine_1 = imagine_1.ravel()
    o_dim_imagine_2 = imagine_2.ravel()

    #calculam norma unui vector (distanta euclidiana)
    norma_1 = np.linalg.norm(o_dim_imagine_1)
    norma_2 = np.linalg.norm(o_dim_imagine_2)

    #normalizam vectorul in unit vector
    v1_normalizat = o_dim_imagine_1 / norma_1
    v2_normalizat = o_dim_imagine_2 / norma_2

    return np.dot(v1_normalizat, v2_normalizat)


#facem media absoluta intre cele 2 imagini
def media_absoluta_imagini(imagine_1, imagine_2):

    medie_imagine_1 = np.mean(imagine_1)
    medie_imagine_2 = np.mean(imagine_2)

    return np.abs(medie_imagine_1 - medie_imagine_2)



def cosin_histograme(imagine_1, imagine_2):

    #da flatten la imagine si dupa calculeaza in procentaje, valorile pixelilor
    histograma_imagine_1, x = np.histogram(imagine_1.flatten(), bins= 50, range= (0,255), density=True)
    histograma_imagine_2, y = np.histogram(imagine_2.flatten(), bins= 50, range= (0,255), density=True)

    #calculeaza similaritatea cosin intre histograme
    similaritate = 1 - cosine(histograma_imagine_1, histograma_imagine_2)

    return similaritate




#facem similaritate cosin dupa ce aplicam fft
def cosin_fft(imagine_1,imagine_2):

    #aplicarea unui fft cu 2 dimensiuni, unde ne raman sine si cosine waves ale imaginii transformate
    #prin abs luam informatiile ce tin de magnitude plot, care ne zic cat de puternica e frecventa
    frecventa_imagine_1 = np.abs(np.fft.fft2(imagine_1)).flatten()
    frecventa_imagine_2 = np.abs(np.fft.fft2(imagine_2)).flatten()

    #calculeaza similaritatea cosin intre frecvente
    similaritate = 1 - cosine(frecventa_imagine_1, frecventa_imagine_2)

    return similaritate


#facem dot product dupa ce aplicam fft
def dot_product_fft(imagine_1, imagine_2):

    #aplicarea unui fft 2 dimensiuni, unde ne raman sine si cosine waves ale imaginii transformate
    #prin abs luam informatiile ce tin de magnitude plot, care ne zic cat de puternica e frecventa
    frecventa_imagine_1 = np.abs(np.fft.fft2(imagine_1)).flatten()
    frecventa_imagine_2 = np.abs(np.fft.fft2(imagine_2)).flatten()


    return np.dot(frecventa_imagine_1, frecventa_imagine_2)



#folosim aceasta functie ca sa construim features-urile pentru antrenare
def construire_df_cu_features(cale_csv):

    df = pd.read_csv(cale_csv)

    #matricea care o sa contina features-urile
    matrice_cu_features = []

    for i, rand in df.iterrows():

        #pentru fiecare rand din dataframes, luam cele 2 imagini
        id_imagine_1 = rand["id_noise_1"]
        id_imagine_2 = rand["id_noise_2"]

        cale_imagine_1 = "/content/data/Archive/samples/" + str(id_imagine_1) + ".npy"
        cale_imagine_2 = "/content/data/Archive/samples/" + str(id_imagine_2) + ".npy"

        #float64 ajuta la o antrenare mai buna a modelului, are mai multe informatii pentru features
        imagine_1 = np.load(cale_imagine_1).astype(np.float64)
        imagine_2 = np.load(cale_imagine_2).astype(np.float64)

        #aplicam toate cele 5 functii pe cele 2 imagini
        dot_prod = dot_product(imagine_1, imagine_2)
        media = media_absoluta_imagini(imagine_1, imagine_2)
        hist = cosin_histograme(imagine_1, imagine_2)
        fft_c = cosin_fft(imagine_1, imagine_2)
        fft_d = dot_product_fft(imagine_1, imagine_2)

        #punem denumirile coloanelor in noul dataframe
        rand_cu_features = {
            "id_noise_1": id_imagine_1,
            "id_noise_2": id_imagine_2,
            'dot_product': dot_prod,
            "abs_mean": media,
            "hist": hist,
            "fft_c": fft_c,
            "fft_d": fft_d
        }

        #pentru test dataframe, nu includem labels
        if "test" not in cale_csv:
             rand_cu_features['label'] = rand['label']

        #adaugam randul cu features ale celor 2 imagini, la restul dataframe-ului si dupa trecem la urmatoarele 2 imagini
        matrice_cu_features.append(rand_cu_features)


    return pd.DataFrame(matrice_cu_features)

#construim cele 3 dataframe-uri
features_antrenare_df = construire_df_cu_features("/content/data/Archive/train.csv")
features_validare_df = construire_df_cu_features("/content/data/Archive/validation.csv")
features_test_df = construire_df_cu_features("/content/data/Archive/test.csv")


#denumiri features
lista_denumiri_features = ['dot_product', "abs_mean", "hist", "fft_c", "fft_d"]

lista_coloane_id = ['id_noise_1', 'id_noise_2']

#cream un correlation matrix ca sa vedem cum interactioneaza feature-urile
matrice_cu_corelatii = features_antrenare_df.loc[:, lista_denumiri_features].corr()

plt.figure(figsize=(10,8))
sns.heatmap(matrice_cu_corelatii, annot=True, cmap='coolwarm', fmt=".2f")
plt.savefig("matrice_cu_corelatii.png")


#facem X si y pentru antrenare, validare, test
antrenare_X = features_antrenare_df[lista_denumiri_features]
antrenare_y = features_antrenare_df['label']

validare_X = features_validare_df[lista_denumiri_features]
validare_y = features_validare_df['label']

test_X = features_test_df[lista_denumiri_features]
id_test = features_test_df[lista_coloane_id]


#construim un stratified cross validation cu 5 folds si datele sunt randomized
stratified_cross_val = StratifiedKFold(n_splits=5, shuffle=True)

suma_predictii_test = np.zeros(len(test_X))
suma_predictii_validare = np.zeros(len(validare_X))

#impartim informatiile de antrenare in cele 5 batch-uri de antrenare si validation, pe care nu il folosim
for bucata_indici_antrenare, bucata_validare in stratified_cross_val.split(antrenare_X, antrenare_y):

    #luam bucata de antrenare pentru acest fold
    bucata_antrenare_X = antrenare_X.iloc[bucata_indici_antrenare]
    bucata_antrenare_y = antrenare_y.iloc[bucata_indici_antrenare]

    #antrenam modelul XGB
    modelul_XGB = XGBClassifier(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=5,
        eval_metric='logloss'
    )
    modelul_XGB.fit(bucata_antrenare_X, bucata_antrenare_y)

    #insumam predictiile pentru test
    suma_predictii_test += modelul_XGB.predict_proba(test_X)[:, 1]

    #insumam predictiile pentru validare
    suma_predictii_validare += modelul_XGB.predict_proba(validare_X)[:, 1]


#evaluam ensemble-ul pe validation data, prin impartirea la numarul de modele create
medie_predictii_validare = suma_predictii_validare / 5

#trebuie sa le transformam in binary int, 0 sau 1
valoare_validare_binara = (medie_predictii_validare >= 0.5).astype(int)

print("Acuratete Validare: ")
print(accuracy_score(validare_y, valoare_validare_binara))


#evaluam ensemble-ul pe test data, prin impartirea la numarul de modele create
medie_predictii_test = suma_predictii_test / 5

#trebuie sa le transformam in binary int, 0 sau 1
valoare_test_binara = (medie_predictii_test >= 0.5).astype(int)


predictii = pd.DataFrame()

#cream un data frame in care sa punem rezultatele de la test, in formatul necesar
predictii['id_pair'] = [
    f"({indice_1},{indice_2})"
    for indice_1, indice_2 in zip(id_test['id_noise_1'], id_test['id_noise_2'])
]

predictii['label'] = valoare_test_binara

#salvam intr-un fisier csv
predictii.to_csv("predictii_XGB.csv", index=False)


#calculam metricile pentru predictiile de validare care nu sunt binare 0/1
valoare_mae = mean_absolute_error(validare_y, medie_predictii_validare)

print("Valoare MAE:")
print(valoare_mae)

valoare_mse = mean_squared_error(validare_y, medie_predictii_validare)

print("Valoare MSE:")
print(valoare_mse)

valoare_spearman_corr, _ = spearmanr(validare_y, medie_predictii_validare)

print("Valoare Spearman correlation:")
print(valoare_spearman_corr)

valoare_kendall_corr, _ = kendalltau(validare_y, medie_predictii_validare)

print("Valoare Kendall correlation:")
print(valoare_kendall_corr)