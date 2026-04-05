import torch.optim as optim

def train_pix2pix(dataloader, num_epochs=100):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize models
    generator = GeneratorUNet().to(device)
    discriminator = PatchGANDiscriminator().to(device)

    # Loss functions
    criterion_GAN = nn.BCEWithLogitsLoss().to(device)
    criterion_pixelwise = nn.L1Loss().to(device)
    
    # Pix2Pix paper recommends lambda weight of 100 for L1 loss
    lambda_pixel = 100 

    # Optimizers (Adam is standard for GANs)
    optimizer_G = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

    for epoch in range(num_epochs):
        for i, batch in enumerate(dataloader):
            # A = Condition (e.g., Sketch), B = Target (e.g., Photo)
            real_A = batch["A"].to(device)
            real_B = batch["B"].to(device)

            # Create labels for PatchGAN (grids of 1s for real, 0s for fake)
            # The size depends on the input image size. For 256x256, it's usually 16x16.
            valid = torch.ones((real_A.size(0), 1, real_A.size(2)//16, real_A.size(3)//16)).to(device)
            fake = torch.zeros((real_A.size(0), 1, real_A.size(2)//16, real_A.size(3)//16)).to(device)

            # ------------------
            #  Train Generator
            # ------------------
            optimizer_G.zero_grad()

            # Generate fake image B from condition A
            fake_B = generator(real_A)

            # GAN loss: Did we fool the discriminator?
            pred_fake = discriminator(fake_B, real_A)
            loss_GAN = criterion_GAN(pred_fake, valid)
            
            # Pixel-wise loss: Is the fake image visually close to the real target image?
            loss_pixel = criterion_pixelwise(fake_B, real_B)

            # Total generator loss
            loss_G = loss_GAN + lambda_pixel * loss_pixel

            loss_G.backward()
            optimizer_G.step()

            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_D.zero_grad()

            # Real loss
            pred_real = discriminator(real_B, real_A)
            loss_real = criterion_GAN(pred_real, valid)

            # Fake loss (detach fake_B so we don't backprop into the generator here)
            pred_fake = discriminator(fake_B.detach(), real_A)
            loss_fake = criterion_GAN(pred_fake, fake)

            # Total discriminator loss
            loss_D = 0.5 * (loss_real + loss_fake)

            loss_D.backward()
            optimizer_D.step()

            # Optional: Print progress
            if i % 100 == 0:
                print(f"[Epoch {epoch}/{num_epochs}] [Batch {i}/{len(dataloader)}] "
                      f"[D loss: {loss_D.item():.4f}] [G loss: {loss_G.item():.4f}]")
