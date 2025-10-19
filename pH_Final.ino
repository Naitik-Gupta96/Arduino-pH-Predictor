// --- LIBRARIES ---
#include <ArduTFLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include <Arduino_OV767X.h>
#include "ph_model.h"

// --- TENSORFLOW LITE GLOBAL VARIABLES ---
constexpr int kTensorArenaSize = 12 * 1024;
uint8_t tensor_arena[kTensorArenaSize];
TfLiteTensor* model_input = nullptr;
TfLiteTensor* model_output = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;

// --- GLOBAL VARIABLES ---
// THE FIX IS HERE: The frameBuffer is now a global variable.
// It is created once in a large memory area, not on the small stack in a loop.
byte frameBuffer[160 * 120 * 2]; // QQVGA resolution, 2 bytes per pixel

void setup() {
  Serial.begin(9600);
  delay(2000); // Prevents the Serial Monitor reset loop.

  Serial.println("--- Real-Time pH Predictor Initializing ---");

  if (!Camera.begin(QQVGA, RGB565, 1)) {
    Serial.println("FATAL: Failed to initialize camera!");
    while (1);
  }
  Serial.println("SUCCESS: Camera initialized.");

  const tflite::Model* model = tflite::GetModel(g_ph_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("FATAL: AI model file is incompatible!");
    while (1);
  }

  static tflite::MicroMutableOpResolver<2> micro_op_resolver;
  if (micro_op_resolver.AddFullyConnected() != kTfLiteOk ||
      micro_op_resolver.AddRelu() != kTfLiteOk) {
    Serial.println("FATAL: Could not add ops to the resolver.");
    while (1);
  }

  static tflite::MicroInterpreter static_interpreter(model, micro_op_resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("FATAL: AllocateTensors() failed.");
    while (1);
  }

  model_input = interpreter->input(0);
  model_output = interpreter->output(0);
  
  Serial.println("SUCCESS: TensorFlow Lite initialized. Ready for predictions.");
  Serial.println("----------------------------------------------------");
}

void loop() {
  // 1. Capture an image.
  Camera.readFrame(frameBuffer);

  // 2. Get the average color from the center of the image.
  long total_r = 0, total_g = 0, total_b = 0;
  int pixel_count = 0;
  int box_size = 10;
  int start_x = (Camera.width() / 2) - (box_size / 2);
  int start_y = (Camera.height() / 2) - (box_size / 2);

  for (int y = start_y; y < start_y + box_size; y++) {
    for (int x = start_x; x < start_x + box_size; x++) {
      int i = (y * Camera.width() + x) * 2;
      
      // The byte order for creating the pixel value.
      int pixelValue = (frameBuffer[i] << 8) | (frameBuffer[i+1]);

      // --- THE FINAL FIX IS HERE ---
      // The camera's red and blue channels are swapped (BGR instead of RGB).
      // We read them in their swapped order and then assign them correctly.
      int b_from_camera = (pixelValue >> 11) & 0x1F; // This is actually RED
      int g_from_camera = (pixelValue >> 5)  & 0x3F; // Green is correct
      int r_from_camera =  pixelValue        & 0x1F; // This is actually BLUE

      // Add the corrected, full 8-bit color values to our totals.
      total_r += (r_from_camera << 3);
      total_g += (g_from_camera << 2);
      total_b += (b_from_camera << 3);
      pixel_count++;
    }
  }

  float avg_r = (float)total_r / pixel_count;
  float avg_g = (float)total_g / pixel_count;
  float avg_b = (float)total_b / pixel_count;
  
  // 3. Run the AI Prediction.
  // We feed the corrected avg_r, avg_g, avg_b to the model.
  model_input->data.f[0] = avg_r / 255.0f;
  model_input->data.f[1] = avg_g / 255.0f;
  model_input->data.f[2] = avg_b / 255.0f;

  interpreter->Invoke();
  float predicted_ph = model_output->data.f[0];

  // 4. Print the result.
  Serial.print("Avg Color (R,G,B): ");
  Serial.print((int)avg_r); Serial.print(", ");
  Serial.print((int)avg_g); Serial.print(", ");
  Serial.print((int)avg_b);
  Serial.print("  =>  Predicted pH: ");
  Serial.println(predicted_ph, 2);

  delay(2000);
}