## Training data

We use some public datasets （e.g. LAION) to obtain training datasets, in particular, we also used some AI-synthesized images. Specifically, we use the face detection model in the insightface library to filter out images containing only 1 face. In order to ensure image quality here, we only use images with a resolution above 1024, we also filter out some images with smaller faces （It might be better to use a face quality scoring model for filtering here, but we haven't done that yet.). We also did some data augmentation, the most important thing is to crop images with different face proportions so that the model can generate images with various face proportions, such as full-body or half-body photos.

