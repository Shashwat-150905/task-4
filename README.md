Pix2Pix relies on two main neural networks:

The Generator (U-Net): Takes the input image and tries to generate the target image. It uses skip connections to preserve high-resolution details.

The Discriminator (PatchGAN): Looks at an input-target pair and guesses if the target is "real" (from the dataset) or "fake" (created by the generator). It classifies patches of the image rather than the whole image at once.
