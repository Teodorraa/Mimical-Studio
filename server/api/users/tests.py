from django.urls import reverse
from django.core import mail
from rest_framework import status
from rest_framework.test import APITestCase

from .models import OTPCode, User


class AuthApiTests(APITestCase):
    def test_register_creates_user_and_returns_token(self):
        response = self.client.post(
            reverse('register'),
            {
                'email': 'newuser@example.com',
                'password': 'MimicalPass123!',
                'password2': 'MimicalPass123!',
            },
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertIn('token', response.data)
        self.assertEqual(response.data['user']['email'], 'newuser@example.com')
        self.assertTrue(User.objects.filter(email='newuser@example.com').exists())

    def test_login_returns_token(self):
        User.objects.create_user(
            username='existinguser',
            email='existing@example.com',
            password='MimicalPass123!',
        )

        response = self.client.post(
            reverse('login'),
            {
                'email': 'existing@example.com',
                'password': 'MimicalPass123!',
            },
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertTrue(response.data['token'])
        self.assertEqual(response.data['user']['email'], 'existing@example.com')

    def test_reset_code_changes_password_and_returns_token(self):
        user = User.objects.create_user(username='existinguser', email='existing@example.com')
        self.client.post(reverse('forgot-password'), {'email': user.email}, format='json')
        otp = OTPCode.objects.get(email=user.email, purpose=OTPCode.Purpose.PASSWORD_RESET)
        self.assertIn(otp.code, mail.outbox[0].body)
        response = self.client.post(
            reverse('reset-password'),
            {'email': user.email, 'code': otp.code, 'new_password': 'MimicalPass456!'},
            format='json',
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertTrue(response.data['token'])
        user.refresh_from_db()
        self.assertTrue(user.check_password('MimicalPass456!'))
        otp.refresh_from_db()
        self.assertTrue(otp.is_used)
