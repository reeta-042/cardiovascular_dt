import React from 'react';
import { View } from 'react-native';
import Svg, { Path } from 'react-native-svg';

export function BrandMark({ size = 56 }: { size?: number }) {
  return (
    <View
      accessible
      accessibilityLabel="CardioTwin logo: paired pulse traces"
      style={{
        width: size,
        height: size,
        borderRadius: size * 0.28,
        backgroundColor: '#102B46',
        alignItems: 'center',
        justifyContent: 'center',
      }}
    >
      <Svg width={size * 0.72} height={size * 0.72} viewBox="0 0 48 48" fill="none">
        <Path
          d="M7 16h7l3-5 4 11 4-8 3 2h13"
          stroke="#69E1C2"
          strokeWidth={2.8}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <Path
          d="M7 32h7l3-5 4 11 4-8 3 2h13"
          stroke="#FFFFFF"
          strokeWidth={2.8}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </Svg>
    </View>
  );
}
