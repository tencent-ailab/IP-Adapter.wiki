## Training data

We use some public datasets （e.g. LAION) to obtain training datasets, in particular, we also used some AI-synthesized images. Specifically, we use the face detection model in the insightface library to filter out images containing only 1 face. In order to ensure image quality here, we only use images with a resolution above 1024, we also filter out some images with smaller faces.

