import React from 'react';
import { Image } from 'react-native';

export function BrandMark({ size = 56 }: { size?: number }) {
  return (
    <Image
      accessible
      accessibilityLabel="CardioTwin app logo"
      source={require('../../assets/icon.png')}
      resizeMode="cover"
      style={{ width: size, height: size, borderRadius: size * 0.24 }}
    />
  );
}
