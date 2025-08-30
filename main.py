import flask
import torch
import torch.optim as optim
import torchvision.transforms.v2 as transforms
from scripts.digit_recognizer_net import DigitRecognizer

app = flask.Flask(__name__)

model = DigitRecognizer()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Load the trained model
if torch.cuda.is_available():
    checkpoint = torch.load('models/digit-recognizer.pth')
else:
    checkpoint = torch.load('models/digit-recognizer.pth', map_location=torch.device('cpu'))

model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

@app.route('/')
def home():
    return flask.render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get the image from the request
    data = flask.request.get_json()
    image = torch.tensor(data['image']).float()
    image = image.reshape(1, 1, 28, 28)

    # Preprocess the image
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    image = transform(image)
    # # Make a prediction
    model.eval()
    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)

    return flask.jsonify({
        'prediction': predicted.item()
    })

if __name__ == "__main__":
    app.run()
