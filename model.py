"""Shared model definition and preprocessing for training and inference."""

import torch
from torch import nn
from torchvision import models, transforms

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Human-readable labels and short descriptions for each dataset folder.
CLASS_INFO = {
    "Fresh": ("Healthy (Fresh)", "No visible disease. The leaf looks healthy."),
    "Insects_eaten_leaves": (
        "Insect Damage",
        "Holes or chewed edges caused by insect feeding (e.g. caterpillars, beetles).",
    ),
    "Leaf_curl": (
        "Leaf Curl",
        "Curling/crinkling of the leaf, often spread by whiteflies (leaf curl virus).",
    ),
    "Leaf_spot": (
        "Leaf Spot",
        "Brown/dark spots from fungal pathogens such as Cercospora.",
    ),
    "Predisposition": (
        "Predisposition",
        "Early stress symptoms; the leaf is vulnerable to developing disease.",
    ),
    "Yellow_vein_mosaic_virus": (
        "Yellow Vein Mosaic Virus",
        "Yellowing along the veins forming a mosaic, transmitted by whiteflies.",
    ),
}


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def train_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.02),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Per-class care guidance shown after a diagnosis. General agronomy tips, not a substitute for an expert.
# severity: 0 healthy, 1 mild, 2 moderate, 3 serious
CARE_INFO = {
    "Fresh": (0, ["Keep up regular watering and balanced fertiliser.", "Scout weekly for early signs of pests."]),
    "Insects_eaten_leaves": (1, [
        "Hand-pick larger caterpillars and beetles where practical.",
        "Spray neem oil (about 5 ml/L) in the evening.",
        "Encourage natural predators such as ladybirds and spiders.",
    ]),
    "Leaf_curl": (2, [
        "Control whiteflies with yellow sticky traps and neem or insecticidal soap.",
        "Remove and destroy badly curled leaves.",
        "Avoid planting next to infected crops.",
    ]),
    "Leaf_spot": (2, [
        "Remove affected leaves and avoid overhead watering.",
        "Improve spacing and airflow between plants.",
        "Apply a copper-based or mancozeb fungicide if it spreads.",
    ]),
    "Predisposition": (1, [
        "Check for water stress, nutrient gaps or heat damage.",
        "Mulch and water consistently.",
        "Re-check in a few days, since the leaf is at risk of developing disease.",
    ]),
    "Yellow_vein_mosaic_virus": (3, [
        "There is no cure. Uproot and destroy infected plants early.",
        "Control whitefly vectors with traps and neem.",
        "Use resistant varieties next season.",
    ]),
}


# Reference text for the Disease guide page: (cause, symptoms, prevention).
GUIDE_INFO = {
    "Fresh": (
        "None. The leaf is healthy.",
        ["Uniform green colour", "Smooth, flat blade with intact edges", "No spots, holes or discolouration"],
        ["Water at the base, not on leaves", "Rotate crops each season", "Scout plants weekly"],
    ),
    "Insects_eaten_leaves": (
        "Chewing insects such as caterpillars, flea beetles and grasshoppers.",
        ["Ragged holes in the blade", "Chewed margins", "Visible insects or droppings on the underside"],
        ["Inspect leaf undersides regularly", "Use neem or biological sprays early", "Keep weeds down around the plot"],
    ),
    "Leaf_curl": (
        "Leaf curl virus, spread mainly by whiteflies.",
        ["Upward or downward curling", "Thickened, brittle veins", "Stunted growth and reduced yield"],
        ["Control whiteflies with sticky traps", "Remove infected plants quickly", "Plant tolerant varieties"],
    ),
    "Leaf_spot": (
        "Fungi such as Cercospora, favoured by warm, humid weather and wet foliage.",
        ["Small brown or dark spots, sometimes with a yellow halo", "Spots merge into larger blotches", "Premature leaf drop"],
        ["Avoid overhead irrigation", "Space plants for airflow", "Clear fallen infected leaves"],
    ),
    "Predisposition": (
        "Environmental or nutritional stress that makes the plant prone to disease.",
        ["Mild yellowing or dullness", "Slight wilting or uneven colour", "No clear spots or holes yet"],
        ["Keep watering even", "Correct nutrient deficiencies", "Shade young plants in extreme heat"],
    ),
    "Yellow_vein_mosaic_virus": (
        "Yellow vein mosaic virus (a begomovirus), spread by whiteflies.",
        ["Bright yellow network along the veins", "Mosaic of yellow and green patches", "Small, pale fruits"],
        ["Use resistant varieties", "Control whiteflies from seedling stage", "Uproot infected plants and remove them from the field"],
    ),
}
