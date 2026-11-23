// USB <-> Dynamixel TTL bridge for the OpenCM9.04 (stand-in for a U2D2).
// The bus baud follows whatever baud the PC opens the port at.
extern "C" void drv_dxl_begin(uint8_t channel);
extern "C" void drv_dxl_tx_enable(uint8_t channel, uint8_t enable);

const uint8_t CH = 0;  // channel 0 = Serial1 = the on-board TTL ports
uint32_t baud = 0;
uint8_t buf[256];

void setup() {
  Serial.begin(115200);  // USB CDC, the baud value is ignored
  drv_dxl_begin(CH);
  drv_dxl_tx_enable(CH, 0);
  pinMode(BOARD_LED_PIN, OUTPUT);
}

void loop() {
  uint32_t b = Serial.getBaudRate();
  if (b != baud && b >= 9600) {
    baud = b;
    Serial1.begin(baud);
    drv_dxl_tx_enable(CH, 0);
  }
  int n = Serial.available();
  if (n > 0) {
    if (n > (int)sizeof(buf)) n = sizeof(buf);
    for (int i = 0; i < n; i++) buf[i] = Serial.read();
    drv_dxl_tx_enable(CH, 1);
    Serial1.write(buf, n);
    Serial1.flush();  // wait until the last byte has left before releasing the line
    drv_dxl_tx_enable(CH, 0);
    digitalWrite(BOARD_LED_PIN, !digitalRead(BOARD_LED_PIN));
  }
  n = 0;
  while (Serial1.available() && n < (int)sizeof(buf)) buf[n++] = Serial1.read();
  if (n) Serial.write(buf, n);
}
