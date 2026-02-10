import numpy as np
import tensorflow as tf
import pandas as pd
from keras import layers, Model, ops
from tensorflow import keras
from keras.models import Sequential
from keras.optimizers import Adam, SGD, RMSprop
from keras.layers import Conv2D, Flatten, Dense, Dropout, MaxPool2D, BatchNormalization, GlobalAveragePooling2D, Input
from keras.layers import RandomFlip, RandomRotation, RandomZoom, Lambda
from keras.callbacks import EarlyStopping
from  matplotlib import pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import spearmanr, kendalltau


#cream o fuctie care ia informatiile din csv-uri
def luat_informatii(cale_csv):

    df = pd.read_csv(cale_csv)

    #cream 2 matrici separate pentru inputs
    #au 4 dimensiuni: cate perechi de imagini sunt, lungimea, latimea si cate canale (aici doar unul)
    matrice_zerouri_1 = np.zeros((len(df), 256, 256, 1))
    matrice_zerouri_2 = np.zeros((len(df), 256, 256, 1))

    #daca citim csv-ul care are date pentru test, nu avem ce valori target sa luam
    if "test" not in cale_csv:
      valori_target = df['label'].values

    else:
      valori_target = df

    #luam fiecare rand din csv
    for i, rand in df.iterrows():

        #pentru cele 2 imagini din rand, luam informatiile din fisierul de samples
        imagine_1 = np.load(f"/content/data/Archive/samples/{rand['id_noise_1']}.npy")
        imagine_2 = np.load(f"/content/data/Archive/samples/{rand['id_noise_2']}.npy")

        matrice_zerouri_1[i, :, :, 0] = imagine_1

        matrice_zerouri_2[i, :, :, 0] = imagine_2

    return [matrice_zerouri_1, matrice_zerouri_2], valori_target
    #astfel am facut rost de perechile de matrici pentru CNN

#incarcam informatiile
perechi_antrenare_X, antrenare_y = luat_informatii('/content/data/Archive/train.csv')
perechi_validare_X, validare_y = luat_informatii('/content/data/Archive/validation.csv')
perechi_test_X, df_test = luat_informatii('/content/data/Archive/test.csv')

#construim modelul siamez CNN
#4 convolutii, cu batch normalization si max pool si dupa urmate de un global pooling si un dense layer pentru FFNN
def construire_siamez(forma_input):

    model = Sequential([

        Input(shape=forma_input),

        #32 de filtre, de marimea 3 pe 3
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPool2D((2, 2), padding='same'),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPool2D((2, 2), padding='same'),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPool2D((2, 2), padding='same'),
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPool2D((2, 2), padding='same'),


        GlobalAveragePooling2D(),
        Dense(512, activation='relu'),



    ])
    return model


#ii dam forma input-ului
retea_de_baza = construire_siamez((256, 256, 1))

#definim cele 2 input-uri
input_1 = Input(shape=(256, 256, 1))
input_2 = Input(shape=(256, 256, 1))

#trecem cele 2 input-uri prin acelasi model, sa aibe aceleasi weights
siamez_1 = retea_de_baza(input_1)
siamez_2 = retea_de_baza(input_2)


#calculeaza distanta L1 intre cei 2 siamezi, ca sa ii compare
def distanta_L1(siamez):

  siamez_1 = siamez[0]
  siamez_2 = siamez[1]

  return ops.abs(siamez_1 - siamez_2)


#creeaza un layer pentru a calcula distanta
distanta = Lambda(distanta_L1)([siamez_1, siamez_2])


#face clasificarea intre cele 2 clase folosind diferenta absoluta
rezultate = Dense(1, activation='sigmoid')(distanta)

#initializam modelul siamez CNN
model_siamez = Model(inputs=[input_1, input_2], outputs= rezultate)

#introducem datele despre invatare si pierdere
model_siamez.compile(optimizer=Adam(learning_rate=0.00001), loss='binary_crossentropy', metrics=['accuracy'])


#antrenam modelul
antrenare = model_siamez.fit(
    x= perechi_antrenare_X,
    y= antrenare_y,
    validation_data=(perechi_validare_X, validare_y),
    batch_size=32,
    epochs=55,
    callbacks=[EarlyStopping(patience=3, restore_best_weights=True)]
)


#calculam pierderea si acuratetea pe datele pentru validare
pierdere, acuratete = model_siamez.evaluate(perechi_validare_X, validare_y)

print("Acuratete Finala Pentru Perechi Validare:")
print(acuratete)

#luam istoricul antrenarii modelului si construim tabele pentru o vizualizare mai buna a procesului de invatare
istoric = antrenare.history


plt.plot(istoric['accuracy'], label='Acuratete Antrenare')
plt.plot(istoric['val_accuracy'], label='Acuratete Validare')

plt.xlabel('Epoci')
plt.ylabel('Acuratete')
plt.legend()
plt.show()


plt.plot(istoric['loss'], label='Pierdere Antrenare')
plt.plot(istoric['val_loss'], label='Pierdere Validare')

plt.xlabel('Epoci')
plt.ylabel('Pierdere')
plt.legend()
plt.show()



#luam probabilitatile in urma aplicarii modelului pe datele pentru test
probabilitati_test = model_siamez.predict(perechi_test_X)

#transformam probabilitatile in niste valori binari pentru a putea clasifica rezultatul
valoare_test_binara = (probabilitati_test > 0.5).astype(int).flatten()


predictii = pd.DataFrame()

#cream un data frame in care sa punem rezultatele de la test, in formatul necesar
predictii['id_pair'] = [
    f"({indice_1},{indice_2})"
    for indice_1, indice_2 in zip(df_test['id_noise_1'], df_test['id_noise_2'])
]

predictii['label'] = valoare_test_binara

#salvam intr-un fisier csv
predictii.to_csv("predictii_CNN.csv", index=False)


#calculam metricile pentru predictiile de validare care nu sunt binare 0/1
probabilitati_validare = model_siamez.predict(perechi_validare_X).flatten()


valoare_mae = mean_absolute_error(validare_y, probabilitati_validare)

print("Valoare MAE:")
print(valoare_mae)

valoare_mse = mean_squared_error(validare_y, probabilitati_validare)

print("Valoare MSE:")
print(valoare_mse)

valoare_spearman_corr, val = spearmanr(validare_y, probabilitati_validare)

print("Valoare Spearman correlation:")
print(valoare_spearman_corr)

valoare_kendall_corr, val = kendalltau(validare_y, probabilitati_validare)

print("Valoare Kendall correlation:")
print(valoare_kendall_corr)
