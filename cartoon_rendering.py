import cv2 as cv
import numpy as np

img_file = 'data/good_image.jpeg'
img = cv.imread(img_file)

smooth_img = img.copy()
for _ in range(2):
    smooth_img = cv.bilateralFilter(smooth_img, 5, 15, 15)

data = smooth_img.reshape((-1, 3)).astype(np.float32)
K = 100
criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 20, 1.0)
_, labels, centers = cv.kmeans(data, K, None, criteria, 10, cv.KMEANS_RANDOM_CENTERS)
centers = np.uint8(centers)
quantized = centers[labels.flatten()].reshape(smooth_img.shape)

gray = cv.cvtColor(smooth_img, cv.COLOR_BGR2GRAY)
gray = cv.medianBlur(gray, 3)
edge = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, 9, 7)

edge_inv = cv.bitwise_not(edge)
kernel = np.ones((3, 3), np.uint8)
edge_inv = cv.morphologyEx(edge_inv, cv.MORPH_CLOSE, kernel)

edge = cv.bitwise_not(edge_inv)

cartoon_img = cv.bitwise_and(quantized, quantized, mask=edge)

hsv = cv.cvtColor(cartoon_img, cv.COLOR_BGR2HSV).astype(np.float32)
hsv[:, :, 1] *= 1.4
hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)

vivid_img = cv.cvtColor(hsv.astype(np.uint8), cv.COLOR_HSV2BGR)

merged = np.hstack((img, vivid_img))

cv.imshow('cartoon_image', merged)
cv.waitKey(0)
cv.destroyAllWindows()