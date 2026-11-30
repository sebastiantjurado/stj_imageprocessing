import cv2 as cv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_validate, cross_val_predict

from scipy.stats import skew, kurtosis, mode

def imageProcesser(fileName, printHistograms=False, generateFeatures=False, saveMasks=False):

    path_masks = "Masks/"

    currImage = cv.imread(fileName, cv.IMREAD_GRAYSCALE)

    if not np.any(currImage):
        return

    # Create High Contrast Image | Tested but not used
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(10, 10))
    contrastImage = clahe.apply(currImage)
    #cv.imwrite(path_masks + "testContrast_" + fileName[5:], contrastImage)


    # Initial mask using inverted binary thresholding with thresh_OTSU - foreground is skin lesion and background is skin
    _, mask = cv.threshold(currImage, 1, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)


    # Mask created to erode away noise in the previous mask - due to small input size 300x300, a small kernel size is used - eroded 2x, opened 2x, eroded 2x again
    erosionShape = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
    erodedMask = cv.erode(mask, erosionShape, iterations=2)
    erodedMask = cv.morphologyEx(erodedMask, cv.MORPH_OPEN, erosionShape, iterations=2)
    erodedMask = cv.erode(erodedMask, erosionShape, iterations=3)


    # Mask created to fill back in important part of image. 5x5 ellipse dilates the image 6 times
    dilateShape = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    dilateMask= cv.morphologyEx(erodedMask, cv.MORPH_CLOSE, dilateShape, iterations=6)


    # Final mask is eroded 2x to reduce the impact of 6 dilations, then dilated twice to smooth out important areas again in case they were removed from erosion
    finalMask = cv.erode(dilateMask, erosionShape, iterations=2)
    finalMask = cv.dilate(finalMask, dilateShape, iterations=2)


    # Application of mask on full color image
    colorImage = cv.imread(fileName)
    maskedImage = cv.bitwise_and(colorImage, colorImage, mask=finalMask)


    if saveMasks:
        cv.imwrite(path_masks + "testMask_" + fileName[5:], mask)
        cv.imwrite(path_masks + "testOpen_" + fileName[5:], erodedMask)
        cv.imwrite(path_masks + "testClose_" + fileName[5:], dilateMask)
        cv.imwrite(path_masks + "finaleMask_" + fileName[5:], finalMask)
        cv.imwrite(path_masks + "maskedImage_" + fileName[5:], maskedImage)


    if not generateFeatures:
        return


    redData = []
    blueData = []
    greenData = []
    hueData = []
    saturationData = []
    valueData = []

    splitImage = cv.split(maskedImage)

    bChannel = splitImage[0]
    gChannel = splitImage[1]
    rChannel = splitImage[2]

    hsvImage = cv.cvtColor(maskedImage, cv.COLOR_BGR2HSV)

    splitImage2 = cv.split(hsvImage)

    hChannel = splitImage2[0]
    sChannel = splitImage2[1]
    vChannel = splitImage2[2]

    for i in range(len(bChannel)):

        for j in range(len(bChannel[i])):

            if bChannel[i][j] == 0 and gChannel[i][j] == 0 and rChannel[i][j] == 0:
                continue

            redData.append(rChannel[i][j])
            blueData.append(bChannel[i][j])
            greenData.append(gChannel[i][j])
            hueData.append(hChannel[i][j])
            saturationData.append(sChannel[i][j])
            valueData.append(vChannel[i][j])

    redData = np.asarray(redData)
    greenData = np.asarray(greenData)
    blueData = np.asarray(blueData)
    hueData = np.asarray(hueData)
    saturationData = np.asarray(saturationData)
    valueData = np.asarray(valueData)

    if printHistograms:
        histogram = plt.hist(redData.flatten(), 256, range=[0, 256])
        plt.title("Red Channel Histogram")
        plt.savefig("histogramRed_" + fileName[5:])
        plt.close()

        histogram = plt.hist(blueData.flatten(), 256, range=[0, 256])
        plt.title("Blue Channel Histogram")
        plt.savefig("histogramBlue_" + fileName[5:])
        plt.close()

        histogram = plt.hist(greenData.flatten(), 256, range=[0, 256])
        plt.title("Green Channel Histogram")
        plt.savefig("histogramGreen_" + fileName[5:])
        plt.close()

        histogram = plt.hist(hueData.flatten(), 256, range=[0, 256])
        plt.title("Hue Channel Histogram")
        plt.savefig("histogramHue_" + fileName[5:])
        plt.close()

        histogram = plt.hist(saturationData.flatten(), 256, range=[0, 256])
        plt.title("Saturation Channel Histogram")
        plt.savefig("histogramSaturation_" + fileName[5:])
        plt.close()

        histogram = plt.hist(valueData.flatten(), 256, range=[0, 256])
        plt.title("Value Channel Histogram")
        plt.savefig("histogramValue_" + fileName[5:])
        plt.close()




    rMean = np.mean(redData)
    rMedian = np.median(redData)
    rMode = mode(redData, axis=None, keepdims=False)[0]
    rMin = np.min(redData)
    rMax = np.max(redData)
    rSD = np.std(redData)
    rSkew = skew(redData, axis=0, bias=True)
    rKurt = kurtosis(redData, axis=0, bias=True)

    gMean = np.mean(greenData)
    gMedian = np.median(greenData)
    gMode = mode(greenData, axis=None, keepdims=False)[0]
    gMin = np.min(greenData)
    gMax = np.max(greenData)
    gSD = np.std(greenData)
    gSkew = skew(redData, axis=0, bias=True)
    gKurt = kurtosis(redData, axis=0, bias=True)

    bMean = np.mean(blueData)
    bMedian = np.median(blueData)
    bMode = mode(blueData, axis=None, keepdims=False)[0]
    bMin = np.min(blueData)
    bMax = np.max(blueData)
    bSD = np.std(blueData)
    bSkew = skew(blueData, axis=0, bias=True)
    bKurt = kurtosis(blueData, axis=0, bias=True)

    hMean = np.mean(hueData)
    hMedian = np.median(hueData)
    hMode = mode(hueData, axis=None, keepdims=False)[0]
    hMin = np.min(hueData)
    hMax = np.max(hueData)
    hSD = np.std(hueData)
    hSkew = skew(hueData, axis=0, bias=True)
    hKurt = kurtosis(hueData, axis=0, bias=True)

    sMean = np.mean(saturationData)
    sMedian = np.median(saturationData)
    sMode = mode(saturationData, axis=None, keepdims=False)[0]
    sMin = np.min(saturationData)
    sMax = np.max(saturationData)
    sSD = np.std(saturationData)
    sSkew = skew(saturationData, axis=0, bias=True)
    sKurt = kurtosis(saturationData, axis=0, bias=True)

    vMean = np.mean(valueData)
    vMedian = np.median(valueData)
    vMode = mode(valueData, axis=None, keepdims=False)[0]
    vMin = np.min(valueData)
    vMax = np.max(valueData)
    vSD = np.std(valueData)
    vSkew = skew(valueData, axis=0, bias=True)
    vKurt = kurtosis(valueData, axis=0, bias=True)

    return [rMean, rMedian, rMode, rMin, rMax, rSD, rSkew, rKurt, gMean, gMedian, gMode, gMin, gMax, gSD, gSkew, gKurt, bMean, bMedian, bMode, bMin, bMax, bSD, bSkew, bKurt, hMean, hMedian, hMode, hMin, hMax, hSD, hSkew, hKurt, sMean, sMedian, sMode, sMin, sMax, sSD, sSkew, sKurt, vMean, vMedian, vMode, vMin, vMax, vSD, vSkew, vKurt]

def generateFeatures():

    table = pd.read_csv("ISIC_2019_Test_GroundTruth.csv")

    melanoma = table[table["MEL"] == 1.0]

    fileNames = table["image"]

    new_tableData = []

    start = time.time()
    for fileName in fileNames:
        image_path = "Test/" + fileName + ".jpg"

        currRow = []

        currRow.append(fileName)

        newFeatures = imageProcesser(image_path, generateFeatures=True)

        for feature in newFeatures:
            currRow.append(feature)

        new_tableData.append(currRow)


    newTable = pd.DataFrame(new_tableData, columns=["image",
                                                    "rMean", "rMedian", "rMode", "rMin", "rMax", "rSD", "rSkew", "rKurt",
                                                    "gMean", "gMedian", "gMode", "gMin", "gMax", "gSD", "gSkew", "gKurt",
                                                    "bMean", "bMedian", "bMode", "bMin", "bMax", "bSD", "bSkew", "bKurt",
                                                    "hMean", "hMedian", "hMode", "hMin", "hMax", "hSD", "hSkew", "hKurt",
                                                    "sMean", "sMedian", "sMode", "sMin", "sMax", "sSD", "sSkew", "sKurt",
                                                    "vMean", "vMedian", "vMode", "vMin", "vMax", "vSD", "vSkew", "vKurt"])

    newTable.to_csv("EngineeredFeatures.csv", index=False)

    print(f"runtime: {time.time() - start}")

    return

def mergeTables():

    labelTable = pd.read_csv("ISIC_2019_Test_GroundTruth.csv")
    featureTable = pd.read_csv("EngineeredFeatures.csv")

    mergedTable = labelTable.merge(featureTable, on="image")

    mergedTable.to_csv("mergedTable.csv", index=False)

    return

def decisionTree():

    print("Experiment: DecisionTree criterion=log_loss cv=5")

    data = pd.read_csv("mergedTable.csv")

    target = data["MEL"]
    baseline = data[data["MEL"] == 1.0]
    print("Naive Baseline: " + str(1 - (len(baseline) / len(target))))

    features = data.drop(columns=["image", "MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "UNK", "score_weight", "validation_weight"])

    scorers = {'Accuracy': 'accuracy', 'roc_auc': 'roc_auc', "F1": "f1", "precision": "precision", "recall": "recall"}

    start_time = time.time()
    clf = DecisionTreeClassifier(criterion="log_loss")
    scores = cross_validate(estimator=clf, X=features, y=target, scoring=scorers, cv=5)

    scores_Acc = scores['test_Accuracy']
    print("Decision Tree Acc: %0.2f (+/- %0.2f)" % (scores_Acc.mean(), scores_Acc.std() * 2))
    scores_AUC = scores['test_roc_auc']
    print("Decision Tree AUC: %0.2f (+/- %0.2f)" % (scores_AUC.mean(), scores_AUC.std() * 2))
    scores_F1 = scores["test_F1"]
    print("Decision Tree f1: %.02f (+/- %0.2f)" % (scores_F1.mean(), scores_F1.std() * 2))
    scores_Precision = scores["test_precision"]
    print("Decision Tree precision: %.02f (+/- %0.2f)" % (scores_Precision.mean(), scores_Precision.std() * 2))
    scores_Recall = scores["test_recall"]
    print("Decision Tree recall: %.02f (+/- %0.2f)" % (scores_Recall.mean(), scores_Recall.std() * 2))

    print("runtime:", time.time() - start_time)

    y_pred = cross_val_predict(clf, features, target, cv=5)
    tn, fp, fn, tp = confusion_matrix(target, y_pred).ravel().tolist()

    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")

    return

def randomForest():

    print("Experiment: RandomForest n_estimators=200 criterion=default cv=5")

    data = pd.read_csv("mergedTable.csv")

    target = data["MEL"]
    baseline = data[data["MEL"] == 1.0]
    print("Naive Baseline: " + str(1 - (len(baseline) / len(target))))

    features = data.drop(columns=["image", "MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "UNK", "score_weight", "validation_weight"])


    scorers = {'Accuracy': 'accuracy', 'roc_auc': 'roc_auc', "F1": "f1", "precision": "precision", "recall": "recall"}

    start_time = time.time()
    clf = RandomForestClassifier(n_estimators=200, criterion="entropy", max_depth=None, min_samples_split=3)
    scores = cross_validate(estimator=clf, X=features, y=target, scoring=scorers, cv=5)

    scores_Acc = scores['test_Accuracy']
    print("Random Forest Acc: %0.2f (+/- %0.2f)" % (scores_Acc.mean(), scores_Acc.std() * 2))
    scores_AUC = scores['test_roc_auc']
    print("Random Forest AUC: %0.2f (+/- %0.2f)" % (scores_AUC.mean(), scores_AUC.std() * 2))
    scores_F1 = scores["test_F1"]
    print("Random Forest f1: %.02f (+/- %0.2f)" % (scores_F1.mean(), scores_F1.std() * 2))
    scores_Precision = scores["test_precision"]
    print("Random Forest precision: %.02f (+/- %0.2f)" % (scores_Precision.mean(), scores_Precision.std() * 2))
    scores_Recall = scores["test_recall"]
    print("Random Forest recall: %.02f (+/- %0.2f)" % (scores_Recall.mean(), scores_Recall.std() * 2))

    print("runtime:", time.time() - start_time)

    y_pred = cross_val_predict(clf, features, target, cv=5)
    tn, fp, fn, tp = confusion_matrix(target, y_pred).ravel().tolist()

    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")

    return

def naiveBayes():

    print("Experiment: Gaussian Naive Bayes")

    data = pd.read_csv("mergedTable.csv")

    target = data["MEL"]
    baseline = data[data["MEL"] == 1.0]
    print("Naive Baseline: " + str(1 - (len(baseline) / len(target))))

    features = data.drop(columns=["image", "MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "UNK", "score_weight", "validation_weight"])


    scorers = {'Accuracy': 'accuracy', 'roc_auc': 'roc_auc', "F1": "f1", "precision": "precision", "recall": "recall"}

    start_time = time.time()
    clf = GaussianNB()
    scores = cross_validate(estimator=clf, X=features, y=target, scoring=scorers, cv=5)

    scores_Acc = scores['test_Accuracy']
    print("Naive Bayes Acc: %0.2f (+/- %0.2f)" % (scores_Acc.mean(), scores_Acc.std() * 2))
    scores_AUC = scores['test_roc_auc']
    print("Naive Bayes AUC: %0.2f (+/- %0.2f)" % (scores_AUC.mean(), scores_AUC.std() * 2))
    scores_F1 = scores["test_F1"]
    print("Naive Bayes f1: %.02f (+/- %0.2f)" % (scores_F1.mean(), scores_F1.std() * 2))
    scores_Precision = scores["test_precision"]
    print("Naive Bayes precision: %.02f (+/- %0.2f)" % (scores_Precision.mean(), scores_Precision.std() * 2))
    scores_Recall = scores["test_recall"]
    print("Naive Bayes recall: %.02f (+/- %0.2f)" % (scores_Recall.mean(), scores_Recall.std() * 2))

    print("runtime:", time.time() - start_time)

    y_pred = cross_val_predict(clf, features, target, cv=5)
    tn, fp, fn, tp = confusion_matrix(target, y_pred).ravel().tolist()

    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")

    return

def kNearestNeighbors():

    print("Experiment: KNN Classifier algorithm=brute cv=5")

    data = pd.read_csv("mergedTable.csv")

    target = data["MEL"]
    baseline = data[data["MEL"] == 1.0]
    print("Naive Baseline: " + str(1 - (len(baseline) / len(target))))

    features = data.drop(columns=["image", "MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "UNK", "score_weight", "validation_weight"])


    scorers = {'Accuracy': 'accuracy', 'roc_auc': 'roc_auc', "F1": "f1", "precision": "precision", "recall": "recall"}

    start_time = time.time()
    clf = KNeighborsClassifier(n_neighbors=5, weights="uniform", algorithm="brute", p=2)
    scores = cross_validate(estimator=clf, X=features, y=target, scoring=scorers, cv=5)

    scores_Acc = scores['test_Accuracy']
    print("KNN Acc: %0.2f (+/- %0.2f)" % (scores_Acc.mean(), scores_Acc.std() * 2))
    scores_AUC = scores['test_roc_auc']
    print("KNN AUC: %0.2f (+/- %0.2f)" % (scores_AUC.mean(), scores_AUC.std() * 2))
    scores_F1 = scores["test_F1"]
    print("KNN f1: %.02f (+/- %0.2f)" % (scores_F1.mean(), scores_F1.std() * 2))
    scores_Precision = scores["test_precision"]
    print("KNN precision: %.02f (+/- %0.2f)" % (scores_Precision.mean(), scores_Precision.std() * 2))
    scores_Recall = scores["test_recall"]
    print("KNN recall: %.02f (+/- %0.2f)" % (scores_Recall.mean(), scores_Recall.std() * 2))

    print("runtime:", time.time() - start_time)

    y_pred = cross_val_predict(clf, features, target, cv=5)
    tn, fp, fn, tp = confusion_matrix(target, y_pred).ravel().tolist()

    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")

    return

def generateMasks(numMasks, melanomaFlag=False):

    table = pd.read_csv("ISIC_2019_Test_GroundTruth.csv")

    melanoma = table[table["MEL"] == 1.0]

    fileNames = table["image"]

    if melanomaFlag:
        fileNames = melanoma["image"]

    counter = 0

    for fileName in fileNames:
        if counter >= numMasks:
            break

        image_path = "Test/" + fileName + ".jpg"

        imageProcesser(image_path, saveMasks=True)

        counter += 1

    return

if __name__ == "__main__":

    generateFeatures()
    mergeTables()
    decisionTree()
    randomForest()
    naiveBayes()
    kNearestNeighbors()

    generateMasks(20)