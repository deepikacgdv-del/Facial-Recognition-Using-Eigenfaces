clc;
clear;
close all;

% Facial Recognition using Eigenvalues
% and Eigenvectors

% Create sample face images
img1 = imresize(imread('peppers.png'),[100 100]);
img2 = imresize(imread('cameraman.tif'),[100 100]);
img3 = imresize(imread('coins.png'),[100 100]);

% Convert into grayscale
img1 = rgb2gray(img1);

% Convert images into vectors
A = [double(img1(:)), ...
    double(img2(:)), ...
    double(img3(:))];

% Calculate mean
m = mean(A,2);

% Subtract mean
A = A-m;

% Covariance matrix
C = A'*A;

% Calculate eigenvalues and eigenvectors
[V,D] = eig(C);

% Sort eigenvalues
[eigenvalues,index] = sort(diag(D),'descend');
V = V(:,index);

% Calculate eigenfaces
eigenfaces = A*V;

% Display eigenvalues
disp('Eigenvalues:');
disp(eigenvalues);

% Display eigenfaces
figure;

for i=1:3
    subplot(1,3,i);
    imagesc(reshape(eigenfaces(:,i),100,100));
    colormap gray;
    axis off;
    title(['Eigenface ',num2str(i)]);
end

sgtitle('Facial Recognition Simulation');

% Display eigenvalue graph
figure;
bar(eigenvalues);
title('Eigenvalues');
xlabel('Eigenvector Number');
ylabel('Eigenvalue');

disp('Simulation Completed');