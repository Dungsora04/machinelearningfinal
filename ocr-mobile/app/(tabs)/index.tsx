import { StatusBar } from 'expo-status-bar';
import { StyleSheet, Text, View, TouchableOpacity, Image, ScrollView, Alert, ActivityIndicator, Platform, Modal, FlatList } from 'react-native';
import * as ImagePicker from 'expo-image-picker';
import * as Clipboard from 'expo-clipboard';
import * as FileSystem from 'expo-file-system/legacy'; // <--- NEW IMPORT
import { useState } from 'react';
import { LinearGradient } from 'expo-linear-gradient';
import MaskedView from '@react-native-masked-view/masked-view';

// ⚠️ KEEP THIS UPDATED WITH YOUR IPCONFIG
const API_URL = 'http://192.168.3.4:5000'; 

const GradientText = (props) => {
  return (
    <MaskedView maskElement={<Text {...props} />}>
      <LinearGradient
        colors={['#22d3ee', '#e879f9']}
        start={{ x: 0, y: 0 }}
        end={{ x: 1, y: 0 }}
      >
        <Text {...props} style={[props.style, { opacity: 0 }]} />
      </LinearGradient>
    </MaskedView>
  );
};

export default function App() {
  const [image, setImage] = useState(null);
  const [loading, setLoading] = useState(false);
  const [ocrData, setOcrData] = useState([]);
  const [activeModel, setActiveModel] = useState(null); 
  const [showMetrics, setShowMetrics] = useState(false);

  // --- NEW: TEST DRAWER STATE ---
  const [modalVisible, setModalVisible] = useState(false);
  const [testFiles, setTestFiles] = useState([]);

  // 1. Fetch File List
  const openTestDrawer = async () => {
    try {
      const response = await fetch(`${API_URL}/test-files`);
      const files = await response.json();
      setTestFiles(files);
      setModalVisible(true);
    } catch (error) {
      Alert.alert("Connection Error", "Could not reach server to get files.");
    }
  };

  // 2. Download & Load File
  const loadTestFile = async (filename) => {
    try {
      setModalVisible(false); // Close modal immediately
      
      // Define where to save on phone
      const localUri = FileSystem.cacheDirectory + filename;

      // Download from Python Server
      const downloadRes = await FileSystem.downloadAsync(
        `${API_URL}/test-images/${filename}`,
        localUri
      );

      if (downloadRes.status === 200) {
        setImage({ uri: downloadRes.uri }); // Set as current image
        setOcrData([]);
        setShowMetrics(false);
        setActiveModel(null);
      } else {
        Alert.alert("Error", "Failed to download image.");
      }
    } catch (error) {
      console.error(error);
      Alert.alert("Error", "Could not save file.");
    }
  };

  const pickImage = async () => {
    const { status } = await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (status !== 'granted') {
      Alert.alert('Permission needed', 'We need access to your gallery!');
      return;
    }
    const result = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ImagePicker.MediaTypeOptions.Images,
      allowsEditing: false, 
      quality: 1,
    });
    if (!result.canceled) {
      setImage(result.assets[0]);
      setOcrData([]); 
      setShowMetrics(false);
      setActiveModel(null);
    }
  };

  const runOCR = async (mode) => {
    if (!image) return;
    setLoading(true);
    setActiveModel(mode);
    setOcrData([]);
    setShowMetrics(false);

    const formData = new FormData();
    formData.append('file', {
      uri: image.uri,
      name: 'upload.jpg',
      type: 'image/jpeg',
    });

    try {
      const endpoint = mode === 'grcnn' ? '/ocr/grcnn' : '/ocr/crnn';
      const response = await fetch(`${API_URL}${endpoint}`, {
        method: 'POST',
        body: formData,
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      const json = await response.json();
      if (json.data) {
        setOcrData(json.data);
        setShowMetrics(true);
      } else {
        Alert.alert("Error", "Server returned no data.");
      }
    } catch (error) {
      console.error(error);
      Alert.alert("Connection Failed", "Check your IP address.");
    } finally {
      setLoading(false);
    }
  };

  const copyToClipboard = async () => {
    if (ocrData.length === 0) return;
    const text = ocrData.map(item => item.text).join(' ');
    await Clipboard.setStringAsync(text);
    Alert.alert("Copied!", "Text has been copied to clipboard.");
  };

  const fullText = ocrData.map(item => item.text).join(' ');

  return (
    <View style={styles.container}>
      <StatusBar style="light" />
      
      {/* HEADER */}
      <View style={styles.header}>
        {/* Quick Load Button (Top Right) */}
        <TouchableOpacity style={styles.quickLoadBtn} onPress={openTestDrawer}>
          <Text style={styles.quickLoadText}>⚡</Text>
        </TouchableOpacity>

        <View style={{ shadowColor: '#22d3ee', shadowOffset: {width: 0, height: 0}, shadowOpacity: 0.8, shadowRadius: 10 }}>
          <GradientText style={styles.headerTitle}>OCR SYSTEM</GradientText>
        </View>
        <Text style={styles.version}>V1.3</Text>
      </View>

      <ScrollView contentContainerStyle={styles.scrollContent}>
        
        {/* IMAGE PREVIEW */}
        <TouchableOpacity onPress={pickImage} style={styles.imageCard}>
          {image ? (
            <Image source={{ uri: image.uri }} style={styles.image} resizeMode="contain" />
          ) : (
            <View style={styles.placeholder}>
              <Text style={styles.placeholderText}>[ TAP TO UPLOAD IMAGE ]</Text>
            </View>
          )}
        </TouchableOpacity>

        {/* CONTROLS */}
        <View style={styles.controls}>
          <TouchableOpacity 
            style={[styles.btn, styles.btnCyan, (!image || loading) && styles.disabled]} 
            onPress={() => runOCR('grcnn')}
            disabled={!image || loading}
          >
            <Text style={styles.btnTextCyan}>EXECUTE GRCNN</Text>
          </TouchableOpacity>

          <TouchableOpacity 
            style={[styles.btn, styles.btnPurple, (!image || loading) && styles.disabled]} 
            onPress={() => runOCR('crnn')}
            disabled={!image || loading}
          >
            <Text style={styles.btnTextPurple}>EXECUTE CRNN</Text>
          </TouchableOpacity>
        </View>

        {loading && <ActivityIndicator size="large" color="#22d3ee" style={{ marginTop: 20 }} />}

        {/* RESULTS AREA */}
        {!loading && ocrData.length > 0 && (
          <View>
            {/* TEXT OUTPUT */}
            <View style={[styles.resultCard, activeModel === 'grcnn' ? styles.borderCyan : styles.borderPurple]}>
              <View style={styles.resultHeader}>
                <Text style={styles.sectionTitle}> >> DECODED TEXT</Text>
                <TouchableOpacity onPress={copyToClipboard}>
                  <Text style={styles.copyBtn}>COPY</Text>
                </TouchableOpacity>
              </View>
              <TouchableOpacity onLongPress={copyToClipboard} activeOpacity={0.7}>
                <View style={styles.terminalBg}>
                  <Text style={styles.terminalText}>{fullText}</Text>
                </View>
              </TouchableOpacity>
            </View>

            {/* CONFIDENCE METRICS */}
            <View style={[styles.resultCard, styles.borderSlate]}>
              <View style={styles.resultHeader}>
                <Text style={styles.sectionTitle}> >> CONFIDENCE METRICS</Text>
                <TouchableOpacity onPress={() => setShowMetrics(!showMetrics)}>
                  <Text style={[
                    styles.copyBtn, 
                    { 
                      borderColor: showMetrics ? '#64748b' : (activeModel === 'grcnn' ? '#22d3ee' : '#e879f9'), 
                      color:       showMetrics ? '#94a3b8' : (activeModel === 'grcnn' ? '#22d3ee' : '#e879f9') 
                    }
                  ]}>
                    {showMetrics ? 'HIDE -' : 'SHOW +'}
                  </Text>
                </TouchableOpacity>
              </View>

              {showMetrics && ocrData.map((item, index) => (
                <View key={index} style={styles.tableRow}>
                  <Text style={styles.tableText} numberOfLines={1}>{item.text}</Text>
                  <Text style={[styles.tableScore, activeModel === 'grcnn' ? styles.textCyan : styles.textPurple]}>
                    {(item.confidence * 100).toFixed(0)}%
                  </Text>
                </View>
              ))}

              {!showMetrics && (
                <Text style={{color: '#475569', fontStyle: 'italic', fontSize: 12}}>
                  {ocrData.length} records hidden...
                </Text>
              )}
            </View>
          </View>
        )}
      </ScrollView>

      {/* --- QUICK LOAD MODAL --- */}
      <Modal
        animationType="slide"
        transparent={true}
        visible={modalVisible}
        onRequestClose={() => setModalVisible(false)}
      >
        <View style={styles.modalOverlay}>
          <View style={styles.modalContent}>
            <View style={styles.modalHeader}>
              <Text style={styles.modalTitle}>>> QUICKLOAD IMAGE</Text>
              <TouchableOpacity onPress={() => setModalVisible(false)}>
                <Text style={styles.closeBtn}>✕</Text>
              </TouchableOpacity>
            </View>
            
            <FlatList
              data={testFiles}
              keyExtractor={(item) => item}
              renderItem={({ item }) => (
                <TouchableOpacity onPress={() => loadTestFile(item)} style={styles.fileItem}>
                  <Text style={styles.fileText}>📄 {item}</Text>
                </TouchableOpacity>
              )}
              ListEmptyComponent={<Text style={styles.emptyText}>No files found in /test folder</Text>}
            />
          </View>
        </View>
      </Modal>

    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#0f172a' },
  header: {
    paddingTop: 60,
    paddingBottom: 20,
    alignItems: 'center',
    borderBottomWidth: 1,
    borderBottomColor: '#1e293b',
    backgroundColor: '#0f172a', 
    zIndex: 10,
    position: 'relative',
  },
  headerTitle: { fontSize: 28, fontWeight: '900', letterSpacing: 1, textAlign: 'center' },
  version: {
    marginTop: 5,
    fontSize: 12,
    color: '#22d3ee',
    borderWidth: 1,
    borderColor: '#22d3ee',
    borderRadius: 4,
    paddingHorizontal: 4,
    fontWeight: 'bold',
    textShadowColor: '#22d3ee',
    textShadowRadius: 5,
  },
  
  // NEW: Quick Load Button
  quickLoadBtn: {
    position: 'absolute',
    top: 55,
    right: 20,
    zIndex: 20,
    backgroundColor: '#1e293b',
    width: 40,
    height: 40,
    borderRadius: 20,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 1,
    borderColor: '#334155',
  },
  quickLoadText: { fontSize: 20 },

  scrollContent: { padding: 20, paddingBottom: 50 },
  imageCard: {
    height: 250,
    backgroundColor: '#1e293b',
    borderRadius: 15,
    borderWidth: 1,
    borderColor: '#334155',
    overflow: 'hidden',
    justifyContent: 'center',
    alignItems: 'center',
    marginBottom: 20,
  },
  image: { width: '100%', height: '100%' },
  placeholder: { alignItems: 'center' },
  placeholderText: { color: '#22d3ee', fontWeight: 'bold', letterSpacing: 1 },
  controls: { flexDirection: 'row', justifyContent: 'space-between', gap: 10 },
  btn: { flex: 1, paddingVertical: 15, borderRadius: 10, alignItems: 'center', borderWidth: 1 },
  btnCyan: { backgroundColor: 'rgba(34, 211, 238, 0.1)', borderColor: '#22d3ee' },
  btnPurple: { backgroundColor: 'rgba(232, 121, 249, 0.1)', borderColor: '#e879f9' },
  btnTextCyan: { color: '#22d3ee', fontWeight: 'bold' },
  btnTextPurple: { color: '#e879f9', fontWeight: 'bold' },
  disabled: { opacity: 0.5 },
  resultCard: {
    marginTop: 25,
    backgroundColor: '#1e293b',
    borderRadius: 10,
    padding: 15,
    borderLeftWidth: 4,
  },
  resultHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 10,
    alignItems: 'center',
  },
  copyBtn: {
    color: '#fff',
    fontWeight: 'bold',
    fontSize: 10,
    borderWidth: 1,
    borderColor: '#64748b',
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 4,
    backgroundColor: '#1e293b',
  },
  borderCyan: { borderLeftColor: '#22d3ee' },
  borderPurple: { borderLeftColor: '#e879f9' },
  borderSlate: { borderLeftColor: '#64748b', marginTop: 15 },
  sectionTitle: { color: '#94a3b8', fontWeight: 'bold', fontSize: 12 },
  terminalBg: {
    backgroundColor: '#000',
    padding: 15,
    borderRadius: 8,
    borderWidth: 1,
    borderColor: '#334155',
  },
  terminalText: {
    color: '#fff',
    fontFamily: Platform.OS === 'ios' ? 'Courier' : 'monospace',
    fontSize: 14,
    lineHeight: 20,
  },
  tableRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    paddingVertical: 10,
    borderBottomWidth: 1,
    borderBottomColor: '#334155',
  },
  tableText: { color: '#cbd5e1', flex: 1, fontFamily: Platform.OS === 'ios' ? 'Courier' : 'monospace' },
  tableScore: { fontWeight: 'bold', marginLeft: 10 },
  textCyan: { color: '#22d3ee' },
  textPurple: { color: '#e879f9' },

  // --- MODAL STYLES ---
  modalOverlay: {
    flex: 1,
    backgroundColor: 'rgba(0,0,0,0.8)',
    justifyContent: 'center',
    padding: 20,
  },
  modalContent: {
    backgroundColor: '#1e293b',
    borderRadius: 15,
    borderWidth: 1,
    borderColor: '#22d3ee',
    maxHeight: '60%',
    overflow: 'hidden',
  },
  modalHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    padding: 15,
    borderBottomWidth: 1,
    borderBottomColor: '#334155',
    backgroundColor: '#0f172a',
  },
  modalTitle: { color: '#22d3ee', fontWeight: 'bold', letterSpacing: 1 },
  closeBtn: { color: '#94a3b8', fontSize: 18, fontWeight: 'bold' },
  fileItem: {
    padding: 15,
    borderBottomWidth: 1,
    borderBottomColor: '#334155',
  },
  fileText: { color: '#cbd5e1', fontSize: 14 },
  emptyText: { color: '#64748b', padding: 20, textAlign: 'center', fontStyle: 'italic' }
});