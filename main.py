from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from rembg import remove, new_session
from PIL import Image
import io
import numpy as np

app = FastAPI()

templates = Jinja2Templates(directory="templates")

# Homepage
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# Better human segmentation model
session = new_session("u2net_human_seg")

@app.post("/passport")
async def create_passport(
    file: UploadFile = File(...),
    bg_color: str = Form("#ffffff"),
    photos_per_row: int = Form(5),
    rows: int = Form(2)
):
    contents = await file.read()
    input_image = Image.open(io.BytesIO(contents)).convert("RGBA")

    output_image = remove(input_image, session=session)
    output_image = output_image.convert("RGBA")

    background = Image.new("RGBA", output_image.size, bg_color)
    final_img = Image.alpha_composite(background, output_image)

    width, height = final_img.size
    crop_width = int(width * 0.8)
    crop_height = int(crop_width * 45 / 35)

    left = (width - crop_width) // 2
    top = int(height * 0.1)

    cropped = final_img.crop((left, top, left + crop_width, top + crop_height))
    passport = cropped.resize((413, 531), Image.LANCZOS)

    passport_np = np.array(passport)
    passport_np = np.clip(passport_np * 1.05, 0, 255).astype(np.uint8)
    passport = Image.fromarray(passport_np)

    border_size = 8
    bordered_passport = Image.new(
        "RGB",
        (passport.width + border_size * 2, passport.height + border_size * 2),
        "black",
    )
    bordered_passport.paste(passport.convert("RGB"), (border_size, border_size))

    photo_width, photo_height = bordered_passport.size

    sheet = Image.new("RGB", (2480, 3508), "white")

    top_margin = 100
    side_margin = 100

    x_spacing = (2480 - 2 * side_margin - (photos_per_row * photo_width)) // max(1, photos_per_row - 1)
    y_spacing = 80

    for r in range(rows):
        for c in range(photos_per_row):
            x = side_margin + c * (photo_width + x_spacing)
            y = top_margin + r * (photo_height + y_spacing)

            if y + photo_height <= 3508:
                sheet.paste(bordered_passport, (x, y))

    img_io = io.BytesIO()
    sheet.save(img_io, format="PNG")
    img_io.seek(0)

    return StreamingResponse(
        img_io,
        media_type="image/png",
        headers={"Content-Disposition": "attachment; filename=passport_sheet.png"},
    )
