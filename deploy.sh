#!/bin/bash
echo "Начинаю обновление бота..."
cd /root/crypto_bot
git pull
sudo systemctl restart cryptobot
echo "Бот успешно обновлен и перезапущен!"
