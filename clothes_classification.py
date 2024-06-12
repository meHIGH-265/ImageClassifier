import csv
import cv2
import json
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


class SimpleBinClassifier:
    def __init__(self, input_size):
        self.weights = np.random.randn(input_size, 1) * 0.01
        self.bias = np.zeros((1, 1))

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def sigmoid_derivative(self, a):
        return a * (1 - a)

    def fit(self, X, y, epochs=1000, learning_rate=0.01):
        X = np.array(X)
        y = np.array(y).reshape(-1, 1)
        m = X.shape[0]

        for epoch in range(epochs):
            # Forward propagation
            Z = np.dot(X, self.weights) + self.bias
            A = self.sigmoid(Z)

            # Compute the cost
            cost = -1 / m * np.sum(y * np.log(A) + (1 - y) * np.log(1 - A))

            # Backward propagation
            dZ = A - y
            dW = 1 / m * np.dot(X.T, dZ)
            dB = 1 / m * np.sum(dZ, axis=0, keepdims=True)

            # Update parameters
            self.weights -= learning_rate * dW
            self.bias -= learning_rate * dB

            if epoch % 100 == 0:
                print(f"Epoch {epoch}, Cost: {cost}")

    def predict(self, X):
        X = np.array(X)
        Z = np.dot(X, self.weights) + self.bias
        A = self.sigmoid(Z)
        prediction = np.array([int(p[0] * 2) for p in A])
        return prediction

    def predict_one(self, x):
        x = np.array(x).reshape(1, -1)
        Z = np.dot(x, self.weights) + self.bias
        A = self.sigmoid(Z)
        return A[0][0]

    def save(self, file_path):
        with open(file_path, 'w') as file:
            json.dump({'weights': self.weights.tolist(), 'bias': self.bias.tolist()}, file)

    def load(self, file_path):
        with open(file_path, 'r') as file:
            data = json.load(file)
            self.weights = data['weights']
            self.bias = data['bias']


class MultiClassClassifier:
    def __init__(self, input_size, categories):
        self.categories = categories
        self.binary_classifiers = {category: SimpleBinClassifier(input_size) for category in categories}
        self.category_coefficients = {category: 1.0 for category in categories}

    def fit(self, TrainInputs, TrainOutputs, epochs=1000, learning_rate=0.01):
        for category in self.categories:
            print('Training for: ', category)
            self.binary_classifiers[category].fit(TrainInputs,
                                                  [int(trainOutput == category) for trainOutput in TrainOutputs],
                                                  epochs=epochs, learning_rate=learning_rate)

    def predict(self, TestInputs):
        predictions = [self.predict_one(testInput) for testInput in TestInputs]
        return predictions

    def predict_one(self, TestInput):
        prediction = {category:
                      self.binary_classifiers[category].predict_one(TestInput) * self.category_coefficients[category]
                      for category in self.categories}

        max_category = ""
        max_probability = 0

        for category in self.categories:
            if prediction[category] > max_probability:
                max_probability = prediction[category]
                max_category = category

        return max_category

    def save(self, file_path):
        data = {}
        for category in self.categories:
            binary_classifier = self.binary_classifiers[category]
            data[category + ' -> weights'] = binary_classifier.weights.tolist()
            data[category + ' -> bias'] = binary_classifier.bias.tolist()
        with open(file_path, 'w') as file:
            json.dump(data, file)

    def load(self, file_path):
        with open(file_path, 'r') as file:
            data = json.load(file)

        for category in self.categories:
            weights = data[category + ' -> weights']
            bias = data[category + ' -> bias']
            binary_classifier = self.binary_classifiers[category]
            binary_classifier.weights = np.array(weights)
            binary_classifier.bias = np.array(bias)


class ImageInformation:
    def __init__(self, image, pixel_values, category, ai_predicted_category=None):
        self.image = image
        self.pixel_values = pixel_values
        self.category = category
        self.ai_predicted_category = ai_predicted_category

    def show_and_wait(self):
        message = self.category
        if self.ai_predicted_category is not None:
            message = 'R: ' + self.category + ' | AI: ' + self.ai_predicted_category

        resized_image = cv2.resize(self.image, (252, 252))

        cv2.imshow(message, resized_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def create_image_from_pixels(pixels, size):
    pixels_array = np.array(pixels, dtype=np.uint8).reshape(size, size)
    image = cv2.cvtColor(pixels_array, cv2.COLOR_GRAY2RGB)
    return image


def read_images_from_csv(csv_file, labels, size=28, amount=None):
    images = []
    with open(csv_file, mode='r') as file:
        reader = csv.reader(file)
        next(reader)
        i = 0
        for row in reader:
            label = labels[int(row[0])]
            pixels = [int(px) for px in row[1:]]
            image = create_image_from_pixels(pixels, size)
            pixels = [px / 256 for px in pixels]
            images.append(ImageInformation(image, pixels, label))

            i += 1

            if amount is None:
                if i % 1000 == 0:
                    print(str(i), '). ', label)
            else:
                if i % 1000 == 0:
                    percentage = i * 100 // amount
                    print(str(percentage), ' %')
                if amount == i:
                    break
    return images


def calculate_accuracy(a, b):
    acc = 0
    for i in range(len(a)):
        if a[i] == b[i]:
            acc += 1
    return acc / len(a)


def display_images_with_categories(image_list):
    # Number of images
    num_images = len(image_list)

    # Calculate the grid size for plotting
    grid_size = int(np.ceil(np.sqrt(num_images)))

    plt.figure(figsize=(12, 12))

    for idx, img_cat in enumerate(image_list):
        # Convert the image to RGB (cv2 loads images in BGR format by default)
        image_rgb = cv2.cvtColor(img_cat.image, cv2.COLOR_BGR2RGB)

        # Determine title color based on prediction correctness
        title_color = 'green' if img_cat.category == img_cat.ai_predicted_category else 'red'

        plt.subplot(grid_size, grid_size, idx + 1)
        plt.imshow(image_rgb, cmap='gray')
        plt.title(f"Actual: {img_cat.category}\nPredicted: {img_cat.ai_predicted_category}", color=title_color)
        plt.axis('off')

    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(true_values, predicted_values, categories):
    # Compute the confusion matrix
    cm = confusion_matrix(true_values, predicted_values, labels=categories)

    # Create a confusion matrix plot
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=categories, yticklabels=categories)

    plt.xlabel('Predicted Values')
    plt.ylabel('True Values')
    plt.title('Confusion Matrix')
    plt.show()


def run(neural_network='train', save=False, with_upgrades=False):
    data_directory = 'Resources/data'
    train_data_file = 'fashion-mnist_train.csv'
    test_data_file = 'fashion-mnist_test.csv'

    train_data_path = '/'.join((data_directory, train_data_file))
    test_data_path = '/'.join((data_directory, test_data_file))

    model_file_path = 'Resources/model/model.txt'

    labels = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    print('\nReading the training data...')
    train_data = read_images_from_csv(train_data_path, labels, amount=1000)
    train_inputs = np.array([train_sample.pixel_values for train_sample in train_data])
    train_outputs = np.array([train_sample.category for train_sample in train_data])
    print('\nReading the testing data...')
    test_data = read_images_from_csv(test_data_path, labels, amount=10000)
    test_inputs = np.array([test_sample.pixel_values for test_sample in test_data])
    test_outputs = np.array([test_sample.category for test_sample in test_data])

    NUMBER_OF_SAMPLES_SHOWN = 0

    for image in train_data[:NUMBER_OF_SAMPLES_SHOWN]:
        image.show_and_wait()
    for image in test_data[:NUMBER_OF_SAMPLES_SHOWN]:
        image.show_and_wait()

    label_count_train = {label: 0 for label in labels}
    for image in train_data:
        label_count_train[image.category] += 1

    label_count_test = {label: 0 for label in labels}
    for image in test_data:
        label_count_test[image.category] += 1

    print('Label Count (Train Data):')
    print(label_count_train)
    print()
    print('Label Count (Test Data):')
    print(label_count_test)
    print()

    nn = MultiClassClassifier(784, labels)
    if neural_network == 'train':
        nn.fit(train_inputs, train_outputs, epochs=5000, learning_rate=0.01)
        if save:
            nn.save(model_file_path)
    else:
        nn.load(model_file_path)

    if with_upgrades:
        nn.category_coefficients['Shirt'] = 1.4
        nn.category_coefficients['Sandal'] = 1.75

    predictions = nn.predict(test_inputs)

    print("\nPredictions: ")
    print(predictions)
    print("\nReality: ")
    print(test_outputs)

    print("\nAccuracy: ", calculate_accuracy(predictions, test_outputs))

    plot_confusion_matrix(test_outputs, predictions, labels)

    for image_info in test_data:
        image_info.ai_predicted_category = nn.predict_one(image_info.pixel_values)
        # image_info.show_and_wait()

    IMAGES_ON_A_LINE = 4
    IMAGES_ON_A_PAGE = IMAGES_ON_A_LINE * IMAGES_ON_A_LINE
    for i in range(IMAGES_ON_A_PAGE, len(test_data), IMAGES_ON_A_PAGE):
        display_images_with_categories(test_data[(i - IMAGES_ON_A_PAGE):i])


run(neural_network='load', save=False, with_upgrades=False)
