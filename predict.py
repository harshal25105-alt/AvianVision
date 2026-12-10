import argparse, torch
from PIL import Image
from torchvision import transforms
from model import EfficientNetB7CBAM


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="outputs/best_model.pth")
    p.add_argument("--image", required=True)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    model = EfficientNetB7CBAM(len(ckpt["classes"]), pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    size = ckpt.get("img_size", 600)
    tfm = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    image = Image.open(args.image).convert("RGB")
    with torch.no_grad():
        probs = model(tfm(image).unsqueeze(0).to(device)).softmax(1)[0]
    values, indices = probs.topk(5)
    for value, index in zip(values.tolist(), indices.tolist()):
        print(f"{ckpt['classes'][index]}: {value*100:.2f}%")


if __name__ == "__main__":
    main()
