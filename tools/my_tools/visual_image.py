import numpy as np
import cv2

image_array = np.array(input_Y_c3[0]).transpose(1, 2, 0)
image_array = (image_array * 255).astype(np.uint8)
cv2.imshow('vis_image', image_array)
cv2.waitKey(0)
cv2.destroyAllWindows()


image_array = np.array(self.inputs['ir_image'][0]).transpose(1, 2, 0)
image_array = (image_array * 255).astype(np.uint8)
cv2.imshow('ir_image', image_array)
cv2.waitKey(0)
cv2.destroyAllWindows()


image_array = np.array(self.inputs['vis_image'][0]).transpose(1, 2, 0)
image_array = (image_array * 255).astype(np.uint8)
cv2.imshow('vis_image', image_array)
cv2.waitKey(0)
cv2.destroyAllWindows()


