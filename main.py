import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # sinon SAM fait planter Python ici (conflit OpenMP)

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datasets import load_dataset
from transformers import pipeline, SamModel, SamProcessor

# YOLOS pour reperer les objets, SAM pour les detourer
detector = pipeline("object-detection", model="hustvl/yolos-small")
sam = SamModel.from_pretrained("facebook/sam-vit-base")
processor = SamProcessor.from_pretrained("facebook/sam-vit-base")

# une image du dataset COCO128 (changer l'indice pour en tester une autre)
image = load_dataset("huudung141434/dzungdz-coco128", split="train")[16]["image"].convert("RGB")
largeur, hauteur = image.size

objets = detector(image, threshold=0.3)


# YOLOS sort parfois plusieurs boites pour le meme objet : on vire les doublons.
# Si deux boites de meme classe se recouvrent beaucoup, on garde la mieux notee.
def recouvrement(a, b):
    x1, y1 = max(a["xmin"], b["xmin"]), max(a["ymin"], b["ymin"])
    x2, y2 = min(a["xmax"], b["xmax"]), min(a["ymax"], b["ymax"])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    aire_a = (a["xmax"] - a["xmin"]) * (a["ymax"] - a["ymin"])
    aire_b = (b["xmax"] - b["xmin"]) * (b["ymax"] - b["ymin"])
    return inter / min(aire_a, aire_b)


objets = sorted(objets, key=lambda o: o["score"], reverse=True)
garde = []
for o in objets:
    if all(o["label"] != g["label"] or recouvrement(o["box"], g["box"]) < 0.6 for g in garde):
        garde.append(o)
objets = garde

for o in objets:
    print(o["label"], round(o["score"], 2), o["box"])

masque_global = np.zeros((hauteur, largeur))

for o in objets:
    b = o["box"]
    xmin, ymin, xmax, ymax = b["xmin"], b["ymin"], b["xmax"], b["ymax"]
    crop = image.crop((xmin, ymin, xmax, ymax))

    # on donne la boite du crop a SAM, ca marche mieux qu'un point au centre
    # (le point tombe parfois sur le fond et on segmente n'importe quoi)
    cw, ch = crop.size
    boite = [[[0, 0, cw, ch]]]
    inputs = processor(crop, input_boxes=boite, return_tensors="pt")
    outputs = sam(**inputs)
    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks, inputs["original_sizes"], inputs["reshaped_input_sizes"]
    )[0]

    # SAM propose 3 masques, on garde le mieux note
    best = outputs.iou_scores[0, 0].argmax()
    mask_crop = masks[0][best].numpy()

    # on recolle ce masque au bon endroit sur l'image entiere
    masque_global[ymin:ymax, xmin:xmax] = np.maximum(
        masque_global[ymin:ymax, xmin:xmax], mask_crop
    )

fig, ax = plt.subplots()
ax.imshow(np.array(image))

# les masques en rouge transparent par-dessus l'image
overlay = np.zeros((hauteur, largeur, 4))
overlay[masque_global > 0] = [1, 0, 0, 0.5]
ax.imshow(overlay)

for o in objets:
    b = o["box"]
    rect = patches.Rectangle(
        (b["xmin"], b["ymin"]),
        b["xmax"] - b["xmin"],
        b["ymax"] - b["ymin"],
        fill=False, edgecolor="black", linewidth=2
    )
    ax.add_patch(rect)
    ax.text(b["xmin"], b["ymin"] - 5, o["label"], color="green", fontsize=9)

ax.axis("off")

# on evite d'ecraser une image deja enregistree
nom = "resultat.png"
i = 1
while os.path.exists(nom):
    nom = f"resultat_{i}.png"
    i += 1
plt.savefig(nom, bbox_inches="tight")
print("image enregistree :", nom)